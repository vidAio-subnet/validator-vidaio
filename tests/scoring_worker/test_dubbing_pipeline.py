"""A dubbing request through the worker: the item's two bundles and an entry's voice
track in, the score packet out. The measurement tool is the stand-in; where the pinned
ffmpeg matters the test needs ffmpeg and says so.

The line that runs through these tests: whatever an entry writes into its file ends in a
packet, and whatever is the validator's own (the item, the tool, the machine) is refused.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import stat
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from tests.scoring_worker.dubbing_support import (
    FFMPEG,
    encode,
    flac_assemble,
    flac_blocks,
    flac_bytes,
    flac_spliced,
    flac_with_comments,
    hostile_files,
    pcm16_wav,
    CLIP_SECONDS,
    LINES,
    RULES,
    WavOnlyDecoder,
    bursts,
    dubbing_backends,
    ingest,
    score_params,
    sha256_of,
    tone,
    write_voice,
)
from vidaio.scoring import ItemScore, ReasonCode, ScoringConfig
from vidaio.scoring.backends_real import MediaToolError, NotConfiguredError
from vidaio.scoring.dubbing_audio import voice_track_recipe, voice_track_recipe_digest, write_float_wav
from vidaio.scoring.dubbing_formula import (
    AspectRule,
    DubbingBreakdown,
    DubbingRules,
    LineCheck,
    rescore,
    rules_digest,
)
from vidaio.scoring.dubbing_item import (
    DubbingItemFiles,
    extract_members,
    load_original,
    original_measurement_bytes,
    read_member,
    write_bundle,
)
from vidaio.competition.orchestrator.config import OrchestratorConfig
from vidaio.competition.orchestrator.scoring_client import dubbing_scoring_timeout
from vidaio.scoring_worker import ScoringBackends, ScoringWorkerConfig, create_app, dubbing_pipeline
from vidaio.scoring_worker import service as worker_service
from vidaio.scoring_worker.config import DubbingWorkerConfig
from vidaio.scoring_worker.dubbing_ingest import IngestError
from vidaio.scoring_worker.dubbing_pipeline import (
    RUNS_PER_REQUEST,
    TIMEOUT_PROOF_SHARE,
    AudioDecodeError,
    AudioDecodeStalled,
    AudioDecodeTooLarge,
    DubbingScoring,
    RequestBudget,
    current_request_budget,
    use_request_budget,
    FfmpegAudioDecoder,
    decode_limit_seconds,
)
from vidaio.scoring_worker.inputs import ScoreRejected
from vidaio.scoring_worker.service import _score_sync
from vidaio.services.protocol import ScoreRequest

requires_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not available")
SCORER = "dubbing-test-scorer"
#: what the first sample of a track makes the stand-in tool do (its FIRST_SAMPLE)
CRASH, HANG, NAN = 0.123456, 0.234567, 0.345678


@dataclass
class World:
    tmp: Path
    config: ScoringWorkerConfig
    backends: ScoringBackends
    item: DubbingItemFiles

    def request(self, voice: Path, *, item: DubbingItemFiles | None = None, **params: Any) -> ScoreRequest:
        item = item or self.item
        return ScoreRequest(
            track="dubbing",
            challenge_id="chal-dubbing",
            item_id=item.served_sha256,
            miner_hotkey="hk-dubbing",
            reference_path=str(item.scoring_path),
            reference_digest=sha256_of(item.scoring_path),
            miner_input_path=str(item.served_path),
            miner_input_digest=sha256_of(item.served_path),
            output_path=str(voice),
            output_digest=sha256_of(voice),
            params={**score_params(self.backends), **params},
        )

    def score(self, voice: Path, **kwargs: Any) -> ItemScore:
        return _score_sync(self.request(voice, **kwargs), self.config, ScoringConfig(), self.backends, SCORER)

    def refused(self, voice: Path, **kwargs: Any) -> ScoreRejected:
        with pytest.raises(ScoreRejected) as caught:
            self.score(voice, **kwargs)
        return caught.value


def make_world(tmp_path: Path, *, decoder: Any | None = None, rate: int = 48000, **settings: Any) -> World:
    config = ScoringWorkerConfig(backend="fake", work_dir=tmp_path / "work", request_timeout=60.0)
    backends = dubbing_backends(tmp_path / "tool", decoder=decoder, **settings)
    item = ingest(tmp_path / "item", backends.dubbing, rate=rate)
    return World(tmp_path, config, backends, item.files)


@pytest.fixture()
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


def spoken(only: set[int] = frozenset({0, 1, 3}), **kwargs: Any) -> np.ndarray:
    """An entry's track: a tone on the given lines (every worded line by default)."""
    return bursts(LINES, rate=48000, only=set(only), **kwargs)


def good_voice(tmp: Path, name: str = "voice.wav", **kwargs: Any) -> Path:
    """An entry that speaks on every worded line and is silent on the cry."""
    return write_voice(tmp / name, spoken(**kwargs))


def with_first_sample(tmp: Path, value: float, name: str) -> Path:
    x = spoken()
    x[0] = value
    return write_voice(tmp / name, x)


def with_scoring_member(world: World, name: str, member: str, data: bytes) -> DubbingItemFiles:
    """The world's item with one member of its scoring bundle replaced."""
    files = extract_members(world.item.scoring_path, world.tmp / f"{name}-x")
    (world.tmp / f"{name}-member").write_bytes(data)
    digest, _ = write_bundle(world.tmp / f"{name}.tar", {**files, member: world.tmp / f"{name}-member"})
    return DubbingItemFiles(**{**world.item.__dict__, "scoring_path": world.tmp / f"{name}.tar",
                               "scoring_sha256": digest})  # fmt: skip


# --- a scored entry --------------------------------------------------------------------


def test_an_entry_is_scored_end_to_end_and_the_packet_keeps_every_lines_values(world):
    item = world.score(good_voice(world.tmp))
    assert item.track == "dubbing" and item.gate_passed and item.violations == []
    assert item.score == 1.0 == item.metrics["final_score"]
    assert item.scorer_version == SCORER
    assert item.content_digest == sha256_of(world.tmp / "voice.wav")
    breakdown = item.breakdown
    assert isinstance(breakdown, DubbingBreakdown) and breakdown.kind == "dubbing"
    assert breakdown.language == "es"
    assert breakdown.measure_runtime == world.backends.dubbing.runtime_commitment()
    # the lines each aspect counts are the ones the item's original could be measured on:
    # all three worded lines for the words, the two of a second and more for the voice
    assert [(a.name, a.applicable, a.passed) for a in breakdown.aspects] == [
        ("words", 3, 3), ("voice", 2, 2), ("cries", 1, 1)
    ]  # fmt: skip
    # the audit record: per line, the entry's values, the original's, every verdict
    assert len(breakdown.lines) == len(LINES)
    first = breakdown.lines[0]
    assert first.values["speech"] == 1.0 and first.values["words.sim"] == 1.0
    assert first.values["voice.own"] == pytest.approx(0.641)
    assert first.original["voice.own"] == pytest.approx(0.641)
    assert first.passed == {"words": True, "voice": True, "cries": None}
    cry = breakdown.lines[2]
    assert cry.nonverbal and cry.values["speech"] == 0.0 and cry.original["speech"] == 1.0
    assert cry.passed == {"words": None, "voice": None, "cries": True}
    # the packet's outcome follows from the values it carries
    assert rescore(breakdown, RULES) == breakdown
    sealed = read_member(world.item.scoring_path, "original.json", max_bytes=1 << 22)
    assert item.metrics == {
        "dub_language": "es",
        "dub_measure_runtime": breakdown.measure_runtime,
        "dub_rules_digest": rules_digest(RULES),
        "dub_original_sha256": hashlib.sha256(sealed).hexdigest(),
        "dub_lines": 4,
        "dub_clip_seconds": CLIP_SECONDS,
        "dub_voice_seconds": CLIP_SECONDS,
        "dub_voice_channels": 1,
        "dub_voice_sha256": item.metrics["dub_voice_sha256"],
        "dub_measure_version": "0.0.1",
        "final_score": 1.0,
    }
    assert item.canonicalization_plan_digest == voice_track_recipe_digest()
    # the worker's own identity map is what every other track's packet carries: the
    # dubbing runtime is in the breakdown, not in it
    assert item.backend_versions == dict(world.backends.versions)


def test_the_same_request_gives_the_same_packet_bytes(world):
    voice = good_voice(world.tmp)
    first, second = world.score(voice), world.score(voice)
    assert first.to_json() == second.to_json()
    # no host path, no time, nothing of the run itself in the packet
    assert str(world.tmp) not in first.to_json() and "seconds\":{" not in first.to_json()


def test_a_line_nobody_could_be_measured_on_is_left_out_for_everybody(world):
    # line 1 is 0.6 s: the tool returns no voice likeness under a second, for the actors
    # as for an entry, so the voice aspect does not count the line at all
    item = world.score(good_voice(world.tmp))
    short = item.breakdown.lines[1]
    assert short.original["voice.own"] is None and short.values["voice.own"] is None
    assert short.passed["voice"] is None and short.passed["words"] is True


def test_an_entry_that_says_nothing_gets_a_packet_and_scores_zero(world):
    # not a refusal: a track with nothing in it is the entry's, and it is worth nothing
    silent = write_voice(world.tmp / "silent.wav", np.zeros(6 * 48000, dtype=np.float32))
    item = world.score(silent)
    assert item.gate_passed and item.score == 0.0
    assert [(a.name, a.applicable, a.passed) for a in item.breakdown.aspects] == [
        ("words", 3, 0), ("voice", 2, 0), ("cries", 1, 1)
    ]  # fmt: skip
    # with rules that hold only measured values, too: nothing measured fails, it does not
    # take the lines out (this request used to be refused, and to halt a competition)
    only_voice = DubbingRules(
        aspects=(AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.6),)),),
        track=RULES.track,
    )
    item = world.score(silent, rules=only_voice.model_dump_json())
    assert item.gate_passed and item.score == 0.0
    assert (item.breakdown.aspects[0].applicable, item.breakdown.aspects[0].passed) == (2, 0)


def test_staying_silent_on_a_weak_line_does_not_take_it_out(world):
    # speaking on line 0 only: lines 1 and 3 are still counted, and fail
    partial = world.score(write_voice(world.tmp / "partial.wav", spoken({0})))
    assert [(a.name, a.applicable, a.passed) for a in partial.breakdown.aspects] == [
        ("words", 3, 1), ("voice", 2, 1), ("cries", 1, 1)
    ]  # fmt: skip
    assert partial.breakdown.lines[3].passed == {"words": False, "voice": False, "cries": None}
    assert partial.score == pytest.approx((1 / 3 * 1 / 2 * 1) ** (1 / 3))


def test_what_an_entry_does_wrong_shows_in_the_aspects(world):
    # silent on the last worded line, and a sound of its own on the cry
    item = world.score(write_voice(world.tmp / "voice.wav", spoken({0, 1, 2})))
    assert item.gate_passed
    assert [(a.name, a.applicable, a.passed) for a in item.breakdown.aspects] == [
        ("words", 3, 2), ("voice", 2, 1), ("cries", 1, 0)
    ]  # fmt: skip
    assert item.score == 0.0  # an aspect nobody passes: the geometric mean is zero
    # a weaker voice: the words are there, the likeness is under the limit
    quiet = world.score(good_voice(world.tmp, "quiet.wav", level=0.05))
    assert [(a.name, a.passed) for a in quiet.breakdown.aspects] == [("words", 3), ("voice", 0), ("cries", 1)]
    assert quiet.score == 0.0


def test_a_broken_track_limit_scores_zero_inside_the_breakdown(world):
    # speech between the lines, and a track a second longer than the clip
    x = spoken()
    x[int(5.7 * 48000) : int(5.95 * 48000)] = 0.2
    chatty = np.concatenate([x, np.zeros(48000, dtype=np.float32)])
    chatty[int(6.2 * 48000) : int(6.8 * 48000)] = 0.2
    item = world.score(write_voice(world.tmp / "voice.wav", chatty))
    assert item.gate_passed and item.score == 0.0
    assert item.breakdown.violations == ("DUB_LENGTH_MISMATCH", "DUB_SPEECH_OUTSIDE_LINES")
    assert item.breakdown.length_difference_seconds == 1.0
    assert item.breakdown.speech_outside_lines_seconds > 0.3
    assert item.breakdown.aspects[0].passed == 3  # the lines are still measured and kept


#: The voice held against the original's own value on the line, not against a fixed one.
RELATIVE = DubbingRules(
    aspects=(
        RULES.aspects[0],
        AspectRule(name="voice", checks=(
            LineCheck(value="voice.own", min_vs_original=-0.02, original_min=0.0, original_max=1.0),)),
        RULES.aspects[2],
    ),
    track=RULES.track,
)


@pytest.mark.parametrize("shape", [dict(per_speaker=True), dict(stereo_dialogue=True),
                                   dict(music_effects=False, video=True)])  # fmt: skip
def test_items_of_every_shape_score(world, shape):
    item = ingest(world.tmp / "shape", world.backends.dubbing, rules=RELATIVE, **shape).files
    level = 0.02 if shape.get("per_speaker") else 0.2  # speak at the stems' own level
    params = {"rules": RELATIVE.model_dump_json()}
    scored = world.score(good_voice(world.tmp, level=level), item=item, **params)
    assert scored.gate_passed, scored.violations
    assert [(a.name, a.applicable, a.passed) for a in scored.breakdown.aspects] == [
        ("words", 3, 3), ("voice", 2, 2), ("cries", 1, 1)
    ]  # fmt: skip
    assert scored.metrics["dub_clip_seconds"] == CLIP_SECONDS


def test_a_limit_against_the_original_follows_the_item_where_a_fixed_one_cannot(world):
    # per-speaker stems are far quieter than a full mix, and the stand-in's voice
    # likeness follows the level: the actors themselves stay under a fixed 0.6. A rule
    # set the original fails is refused when the item is brought in...
    with pytest.raises(IngestError, match="the original itself fails 67% of its lines"):
        ingest(world.tmp / "fixed", world.backends.dubbing, per_speaker=True)
    # ...and the same check held against the original's own value fits the item
    item = ingest(world.tmp / "relative", world.backends.dubbing, rules=RELATIVE, per_speaker=True).files
    params = {"rules": RELATIVE.model_dump_json()}
    at_level = world.score(good_voice(world.tmp, "level.wav", level=0.02), item=item, **params)
    assert at_level.score == 1.0
    assert at_level.breakdown.lines[0].original["voice.own"] == at_level.breakdown.lines[0].values["voice.own"]
    # on an item whose actors are louder the same rule asks for more: 0.606 would pass a
    # fixed 0.6, and is under the actors' own 0.641 by more than the rule allows
    louder_item = ingest(world.tmp / "louder", world.backends.dubbing, rules=RELATIVE).files
    under = world.score(good_voice(world.tmp, "under.wav", level=0.15), item=louder_item, **params)
    assert [(a.name, a.passed) for a in under.breakdown.aspects] == [("words", 3), ("voice", 0), ("cries", 1)]
    assert under.breakdown.lines[0].values["voice.own"] == pytest.approx(0.606)
    assert under.breakdown.lines[0].original["voice.own"] == pytest.approx(0.641)
    far = DubbingRules(
        aspects=(
            RULES.aspects[0],
            AspectRule(name="voice", checks=(
                LineCheck(value="voice.own", min_ratio_to_original=1.2, original_min=0.0, original_max=1.0),)),
        ),
        track=RULES.track,
    )
    louder = world.score(good_voice(world.tmp, "loud.wav", level=0.4), item=item, rules=far.model_dump_json())
    assert louder.score == 1.0  # 0.5 + 0.28 against 1.2 x (0.5 + 0.014)
    same = world.score(good_voice(world.tmp, "same.wav", level=0.02), item=item, rules=far.model_dump_json())
    assert same.score == 0.0


# --- the entry's failure, with a reason ------------------------------------------------


def _failed(item: ItemScore, code: ReasonCode) -> None:
    assert not item.gate_passed and item.score == 0.0 and item.breakdown is None
    assert [v.code for v in item.violations] == [code]
    assert item.violations[0].detail  # a reason a person can read
    assert "final_score" not in item.metrics and item.metrics["dub_clip_seconds"] == CLIP_SECONDS


def test_a_file_that_is_not_wav_or_flac_is_the_entrys_failure(world):
    junk = world.tmp / "voice.bin"
    junk.write_bytes(b"this is not sound at all" * 50)
    item = world.score(junk)
    _failed(item, ReasonCode.VOICE_TRACK_FORMAT)
    assert item.violations[0].detail == "the voice track is not a WAV or FLAC file"
    # the reason names no path of this machine: the packet is the same on an auditor's
    assert str(world.tmp) not in item.to_json()
    assert item.to_json() == world.score(junk).to_json()
    # 48 kHz and nothing else: a track at another rate is not resampled, it is refused
    slow = write_voice(world.tmp / "44.wav", bursts(LINES, rate=44100, only={0, 1, 3}), 44100)
    item = world.score(slow)
    _failed(item, ReasonCode.VOICE_TRACK_FORMAT)
    assert item.violations[0].detail == "the voice track is at 44100 Hz, not 48000 Hz"


@pytest.mark.parametrize("bits", [16, 24])
def test_integer_pcm_is_read_as_it_is(world, bits):
    # the same sound as 16-bit or 24-bit PCM scores as the float file does: no decoder
    # is involved for a WAV file (the world's stand-in decoder reads none of these)
    whole = np.round(spoken().astype(np.float64) * (1 << (bits - 1))).astype(np.int32)
    width = bits // 8
    payload = b"".join(int(v).to_bytes(width, "little", signed=True) for v in whole)
    fmt = struct.pack("<HHIIHH", 1, 1, 48000, 48000 * width, width, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(payload))
    path = world.tmp / f"pcm{bits}.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body) + len(payload)) + body + payload)
    item = world.score(path)
    assert item.gate_passed and item.score == 1.0
    assert item.metrics["dub_voice_seconds"] == CLIP_SECONDS


def test_a_track_without_samples_is_the_entrys_failure(world):
    empty = write_voice(world.tmp / "voice.wav", np.zeros(0, dtype=np.float32))
    _failed(world.score(empty), ReasonCode.VOICE_TRACK_EMPTY)


def test_a_track_far_longer_than_the_clip_is_not_measured(world):
    limit = decode_limit_seconds(CLIP_SECONDS)
    assert limit == CLIP_SECONDS + 30.0  # twice the clip at least, and 30 s of slack
    long = write_voice(world.tmp / "voice.wav", np.zeros(int((limit + 0.5) * 48000), dtype=np.float32))
    item = world.score(long)
    _failed(item, ReasonCode.VOICE_TRACK_TOO_LONG)
    assert item.violations[0].limit == limit
    # one a little longer than the clip IS measured: the track-length rule sees it
    longer = np.concatenate([spoken(), np.zeros(96000, dtype=np.float32)])
    measured = world.score(write_voice(world.tmp / "longer.wav", longer))
    assert measured.gate_passed and measured.breakdown.violations == ("DUB_LENGTH_MISMATCH",)


def test_a_track_with_more_than_two_channels_is_refused(world):
    write_float_wav(world.tmp / "voice.wav", np.zeros((48000, 3), dtype=np.float32))
    item = world.score(world.tmp / "voice.wav")
    _failed(item, ReasonCode.VOICE_TRACK_FORMAT)
    assert item.violations[0].detail == "the voice track has 3 channels; one or two are read"


def _raw_float_wav(path: Path, samples: np.ndarray) -> Path:
    """A float WAV with whatever samples are given (the writer refuses what is not finite)."""
    write_float_wav(path, np.zeros_like(samples))
    data = bytearray(path.read_bytes())
    payload = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    data[-len(payload) :] = payload
    path.write_bytes(bytes(data))
    return path


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_sample_that_is_not_a_number_is_the_entrys_failure(world, bad):
    # one such sample in a float file used to bring the worker down with a 500, which
    # the authority retries and then stops the whole competition on
    x = spoken()
    x[1000] = bad
    item = world.score(_raw_float_wav(world.tmp / "voice.wav", x))
    _failed(item, ReasonCode.VOICE_TRACK_NOT_FINITE)
    assert item.violations[0].detail == "the voice track holds a sample that is not a finite number"
    assert item.to_json() == world.score(world.tmp / "voice.wav").to_json()


def test_samples_far_outside_the_range_are_clipped_and_the_track_is_measured(world):
    # one stereo frame of 3e38: the average of the two channels overflows unless the
    # samples are clipped first. Clipped, it is a click of one sample, and the track scores
    mono = spoken()
    stereo = np.stack([mono, mono], axis=1)
    stereo[int(1.0 * 48000)] = [3e38, 3e38]  # inside line 0
    item = world.score(_raw_float_wav(world.tmp / "voice.wav", stereo))
    assert item.gate_passed and item.score == 1.0
    # the same track with that frame at full scale is the same canonical track
    stereo[int(1.0 * 48000)] = [1.0, 1.0]
    same = world.score(_raw_float_wav(world.tmp / "clipped.wav", stereo))
    assert same.metrics["dub_voice_sha256"] == item.metrics["dub_voice_sha256"]


def test_a_stereo_track_is_measured_as_the_average_of_its_channels(world):
    mono = spoken()
    write_float_wav(world.tmp / "stereo.wav", np.stack([mono, mono], axis=1))
    as_stereo = world.score(world.tmp / "stereo.wav")
    as_mono = world.score(write_voice(world.tmp / "mono.wav", mono))
    assert as_stereo.metrics["dub_voice_channels"] == 2 and as_mono.metrics["dub_voice_channels"] == 1
    # the same canonical track, so the same measured values
    assert as_stereo.metrics["dub_voice_sha256"] == as_mono.metrics["dub_voice_sha256"]
    assert as_stereo.breakdown == as_mono.breakdown


# --- the tool fails on a track ---------------------------------------------------------


def _runs(world: World) -> int:
    """How often the stand-in tool was started (it leaves a line per run, beside its
    folder: the folder itself holds nothing but the tool)."""
    log = Path(world.backends.dubbing.measure._package_dir).parent / "runs.log"
    return len(log.read_text().splitlines()) if log.exists() else 0


@pytest.fixture()
def counting(tmp_path: Path) -> World:
    """A world whose stand-in notes every run it starts."""
    config = ScoringWorkerConfig(backend="fake", work_dir=tmp_path / "work", request_timeout=60.0)
    backends = dubbing_backends(tmp_path / "tool")
    main = Path(backends.dubbing.measure._package_dir) / "__main__.py"
    note = (
        "\nwith open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs.log'), 'a') as _f:\n"
        "    _f.write('run\\n')\n"
    )
    text = main.read_text()
    assert "\nFRAME = 0.01" in text
    main.write_text(text.replace("\nFRAME = 0.01", note + "\nFRAME = 0.01", 1))
    item = ingest(tmp_path / "item", backends.dubbing)
    return World(tmp_path, config, backends, item.files)


def test_a_track_the_tool_falls_over_on_is_the_entrys_failure_once_the_worker_is_shown_sound(counting):
    world = counting
    before = _runs(world)
    item = world.score(with_first_sample(world.tmp, CRASH, "crash.wav"))
    _failed(item, ReasonCode.VOICE_TRACK_UNMEASURABLE)
    assert "ended with an error on this voice track, twice" in item.violations[0].detail
    assert "between the two runs measured the item's own original dialogue" in item.violations[0].detail
    assert (item.metrics["dub_tool_failure"], item.metrics["dub_measure_attempts"]) == ("crashed", 2)
    # the item's original once (the first request on this item), then the entry, the
    # original again, the entry again
    assert _runs(world) - before == 4
    # a second track that fails on the same item: the original IS measured again, between
    # its two runs. What the first failure showed is not reused for the second
    again = world.score(with_first_sample(world.tmp, CRASH, "crash2.wav"))
    _failed(again, ReasonCode.VOICE_TRACK_UNMEASURABLE)
    assert _runs(world) - before == 7
    # the packet says nothing of this machine, and is the same every time
    assert str(world.tmp) not in item.to_json()
    assert item.to_json() == world.score(world.tmp / "crash.wav").to_json()
    # and a sound track on the same item scores as ever
    assert world.score(good_voice(world.tmp)).score == 1.0


def test_a_track_the_tool_never_finishes_is_the_entrys_failure_too(tmp_path):
    # a run on this 6 s clip gets 4.2 s + 0.1 s per second of clip
    world = make_world(tmp_path, timeout_base_seconds=4.2, timeout_per_line=0.0, timeout_per_clip_second=0.1)
    assert world.backends.dubbing.run_seconds(CLIP_SECONDS, len(LINES)) == pytest.approx(4.8)
    item = world.score(with_first_sample(world.tmp, HANG, "hang.wav"))
    _failed(item, ReasonCode.VOICE_TRACK_UNMEASURABLE)
    assert "did not finish in the time a run is given" in item.violations[0].detail
    assert item.metrics["dub_tool_failure"] == "timed_out"


def test_a_run_out_of_time_is_not_held_against_the_entry_on_a_worker_that_is_slow_itself(tmp_path, monkeypatch):
    # the item's own original takes this worker more than half of the time a run is
    # given: a track's run that ran out of time says nothing about the track then
    world = make_world(tmp_path, timeout_base_seconds=2.4, timeout_per_line=0.0,
                       timeout_per_clip_second=0.1)  # 3 s a run
    assert TIMEOUT_PROOF_SHARE == 0.5
    ticks = iter(range(0, 1000, 2))  # every reading of the clock is 2 s after the last
    monkeypatch.setattr(dubbing_pipeline, "_clock", lambda: float(next(ticks)))
    exc = world.refused(with_first_sample(world.tmp, HANG, "hang.wav"))
    assert (exc.status_code, exc.payload["error"]) == (422, "dubbing_measurement_failed")
    assert "over half of the 3 s a run is given" in exc.payload["detail"]
    # a run that fell over is another matter: the time plays no part in it
    item = world.score(with_first_sample(world.tmp, CRASH, "crash.wav"))
    _failed(item, ReasonCode.VOICE_TRACK_UNMEASURABLE)


# --- time follows the clip -------------------------------------------------------------


def _shipped_scoring(**dubbing: Any) -> DubbingScoring:
    """The pipeline as the worker's config builds it (no tool is started for this)."""
    section = DubbingWorkerConfig(python="python", models="models", **dubbing)
    return worker_service.dubbing_scoring(ScoringWorkerConfig(backend="fake", dubbing=section))


def test_a_run_and_a_request_get_time_by_the_items_size():
    scoring = _shipped_scoring()
    # one run: 300 s, 120 s per line of the script, 5 s per second of clip, at most two hours
    assert [scoring.run_seconds(clip, lines) for clip, lines in ((0, 0), (60, 13), (83, 23), (600, 200))] == [
        300.0, 2160.0, 3475.0, 7200.0
    ]  # fmt: skip
    # one request: a fixed 300 s and four runs (the item's original once per item, the
    # entry's run, and after a failure the original again and the entry again)
    assert RUNS_PER_REQUEST == 4
    assert [scoring.request_budget_seconds(clip, lines) for clip, lines in ((0, 0), (60, 13), (600, 200))] == [
        1500.0, 8940.0, 29100.0
    ]  # fmt: skip
    # every part is a setting of the worker's dubbing section
    other = _shipped_scoring(timeout_seconds=9000.0, timeout_base_seconds=100.0, timeout_per_line=10.0,
                             timeout_per_clip_second=20.0, request_base_seconds=50.0)  # fmt: skip
    assert other.run_seconds(300, 30) == 6400.0 and other.request_budget_seconds(300, 30) == 25650.0
    assert _shipped_scoring().ingest_original_max_share == 0.3
    assert _shipped_scoring(ingest_original_max_share=0.2).ingest_original_max_share == 0.2


def test_the_defaults_fit_what_was_measured_on_the_slower_machine():
    # the tool was run on two machines. Per line of the script it took 15 to 19 s on one
    # and 32 to 34 s on the other; an item's original is brought in only when it takes at
    # most 0.3 of one run's time, and a worker holds a run that ran out of time against
    # an entry only when the original fits in half of it
    scoring = _shipped_scoring()
    share = scoring.ingest_original_max_share
    assert share < TIMEOUT_PROOF_SHARE
    for clip, lines, fast, slow in ((56.63, 13, 214.1, 420.4), (82.84, 23, 357.3, 768.7)):
        run = scoring.run_seconds(clip, lines)
        assert fast <= slow <= share * run
        # a validator may be this much slower than the machine that brought the item in
        assert TIMEOUT_PROOF_SHARE * run / slow > 1.6
    # at 34 s a line an item passes the ingest whatever its length, up to about 60 lines
    for lines in (1, 10, 30, 60):
        assert 34.0 * lines <= share * scoring.run_seconds(4.0 * lines, lines), lines
    assert 34.0 * 70 > share * scoring.run_seconds(280.0, 70)
    # the orchestrator's scoring client waits by the same rule, above the worker's
    # budget and the wait for a slot, for every size
    queue_wait = ScoringWorkerConfig(backend="fake").queue_wait_timeout_seconds
    orchestrator = OrchestratorConfig()
    for clip, lines in ((0, 0), (6, 4), (57, 13), (83, 23), (240, 60), (3600, 900)):
        client = dubbing_scoring_timeout(
            clip,
            lines,
            base_seconds=orchestrator.dubbing_scoring_timeout_base_seconds,
            per_line=orchestrator.dubbing_scoring_timeout_per_line,
            per_clip_second=orchestrator.dubbing_scoring_timeout_per_clip_second,
        )
        assert client == dubbing_scoring_timeout(clip, lines)  # the client's own defaults
        assert client >= scoring.request_budget_seconds(clip, lines) + queue_wait, (clip, lines)
    # and no other track's budget moved
    assert ScoringWorkerConfig(backend="fake").request_timeout == 1800.0
    assert orchestrator.scoring_timeout_seconds == 1900.0


async def test_a_request_budget_ends_a_wait_and_can_be_moved_while_waiting():
    loop = asyncio.get_running_loop()
    # spent: the wait ends, and the work is left to whoever stops it
    never = loop.create_future()
    budget = RequestBudget(0.2)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="ran past its"):
        await budget.wait(never)
    assert 0.15 <= time.monotonic() - started < 2.0 and not never.done()
    # moved from another thread while the request waits (the scoring thread does this
    # once it has read the clip's length)
    work = loop.create_future()
    budget = RequestBudget(0.3)
    threading.Timer(0.1, budget.set_seconds, args=(30.0,)).start()
    loop.call_later(0.8, work.set_result, "packet")
    assert await budget.wait(work) == "packet"
    assert budget.seconds == 30.0 and 29.0 < budget.remaining() < 30.0
    # what the work raises comes through as it is
    broken = loop.create_future()
    broken.set_exception(MediaToolError("ffmpeg died", argv=["ffmpeg"]))
    with pytest.raises(MediaToolError):
        await RequestBudget(5.0).wait(broken)
    never.cancel()


def test_the_pipeline_sets_the_budget_from_the_clip_it_read(tmp_path):
    world = make_world(tmp_path)
    budget = RequestBudget(world.config.request_timeout)
    assert budget.seconds == 60.0 and current_request_budget() is None
    with use_request_budget(budget):
        assert current_request_budget() is budget
        assert world.score(good_voice(world.tmp)).score == 1.0
    assert current_request_budget() is None
    # 300 s fixed and four runs of 300 s + 120 s for each of the 4 lines + 5 s per second
    assert budget.seconds == world.backends.dubbing.request_budget_seconds(CLIP_SECONDS, len(LINES)) == 3540.0
    # an item that is refused before its clip is known leaves the budget as it was
    untouched = RequestBudget(60.0)
    with use_request_budget(untouched):
        world.refused(good_voice(world.tmp), measure_runtime="0" * 64)
    assert untouched.seconds == 60.0


async def test_over_http_a_dubbing_request_outlives_the_workers_one_budget(tmp_path):
    # a request that takes longer than the worker's budget for every other track (1 s
    # here) and less than what its clip is given: two runs that run out of time (3 s
    # each) and the run on the original. It is answered, not cut off with a 504
    world = make_world(tmp_path, timeout_base_seconds=2.4, timeout_per_line=0.0, timeout_per_clip_second=0.1)
    config = world.config.model_copy(update={"request_timeout": 1.0})
    voice = with_first_sample(world.tmp, HANG, "hang.wav")
    app = create_app(config, world.backends)
    started = time.monotonic()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker") as client:
        answer = await client.post("/score", json=world.request(voice).model_dump())
    assert time.monotonic() - started > 5.0
    assert answer.status_code == 200, answer.text
    packet = ItemScore.from_json(answer.json()["item_score_json"])
    assert [v.code for v in packet.violations] == [ReasonCode.VOICE_TRACK_UNMEASURABLE]
    assert packet.metrics["dub_tool_failure"] == "timed_out"


def test_a_number_that_is_not_finite_in_the_tools_output_counts_as_not_measured(world):
    sound = DubbingRules(
        aspects=(
            RULES.aspects[0],
            AspectRule(name="sound", checks=(
                LineCheck(value="quality", min_vs_original=-0.5, original_min=1.0, original_max=5.0),)),
        ),
        track=RULES.track,
    )
    world_item = ingest(world.tmp / "sound", world.backends.dubbing, rules=sound).files
    params = {"rules": sound.model_dump_json()}
    good = world.score(good_voice(world.tmp), item=world_item, **params)
    assert [(a.name, a.applicable, a.passed) for a in good.breakdown.aspects] == [("words", 3, 3), ("sound", 3, 3)]
    # the tool writes NaN for the quality of every line of this track
    item = world.score(with_first_sample(world.tmp, NAN, "nan.wav"), item=world_item, **params)
    assert item.gate_passed and item.score == 0.0
    assert [(a.name, a.applicable, a.passed) for a in item.breakdown.aspects] == [("words", 3, 3), ("sound", 3, 0)]
    assert item.breakdown.lines[0].values["quality"] is None
    assert "NaN" not in item.to_json()


def test_a_tool_that_fails_on_everything_is_the_validators(world):
    voice = good_voice(world.tmp)
    assert world.score(voice).score == 1.0
    # the tool is broken now (as a missing model file would break it): it fails on the
    # entry's track, on the repeat, and on the item's own original
    package = Path(world.backends.dubbing.measure._package_dir)
    world.backends.dubbing.measure._attestation  # the commitment was made before it broke
    (package / "__main__.py").write_text("import sys\nsys.exit('a model file is not the pinned one')\n")
    exc = world.refused(voice)
    assert (exc.status_code, exc.payload["error"]) == (422, "dubbing_measurement_failed")
    assert "the item's own original could not be measured" in exc.payload["detail"]
    assert "field" not in exc.payload  # nothing here blames the entry's file


def test_a_worker_that_does_not_reproduce_the_items_original_scores_nothing(world):
    sealed = load_original(read_member(world.item.scoring_path, "original.json", max_bytes=1 << 22))
    # the item as another machine would have measured it: one number of the actor's own
    # measures differs. This worker does not measure the item as it was sealed, so it
    # scores nothing on it: not a sound entry, not a failing one
    moved = {**sealed, "tool": {"version": sealed["tool_version"]}}
    moved["lines"] = [dict(line) for line in sealed["lines"]]
    moved["lines"][0] = {**moved["lines"][0], "actor": {**moved["lines"][0]["actor"], "quality": 1.234}}
    other = with_scoring_member(
        world, "moved", "original.json",
        original_measurement_bytes(moved, measure_runtime=sealed["measure_runtime"]),
    )  # fmt: skip
    for voice in (good_voice(world.tmp), with_first_sample(world.tmp, CRASH, "crash.wav")):
        exc = world.refused(voice, item=other)
        assert (exc.status_code, exc.payload["error"], exc.payload["field"]) == (
            422, "dubbing_original_mismatch", "reference"
        )  # fmt: skip
        assert "does not measure the item's own original as the item's sealed measurement" in exc.payload["detail"]


def test_a_sealed_yardstick_is_measured_again_before_it_is_used(world):
    # the yardstick decides which checks apply: with the original's voice values taken
    # out of the sealed file, the voice aspect would count no line and a weak voice
    # would score 1.0 with every check clean. A sealed file is only a claim: the worker
    # measures the original itself and refuses a file that is not what it measures
    quiet = good_voice(world.tmp, "quiet.wav", level=0.05)
    honest = world.score(quiet)
    assert honest.score == 0.0 and [(a.name, a.passed) for a in honest.breakdown.aspects][1] == ("voice", 0)
    sealed = load_original(read_member(world.item.scoring_path, "original.json", max_bytes=1 << 22))
    gutted = {**sealed, "tool": {"version": sealed["tool_version"]}}
    gutted["original"] = {**sealed["original"],
                          "lines": [{k: v for k, v in row.items() if k != "voice"}
                                    for row in sealed["original"]["lines"]]}  # fmt: skip
    forged = with_scoring_member(
        world, "gutted", "original.json",
        original_measurement_bytes(gutted, measure_runtime=sealed["measure_runtime"]),
    )  # fmt: skip
    exc = world.refused(quiet, item=forged)
    assert (exc.status_code, exc.payload["error"]) == (422, "dubbing_original_mismatch")


def test_the_original_is_measured_once_per_item_and_the_proof_every_time(counting):
    world = counting
    before = _runs(world)
    voice = good_voice(world.tmp)
    assert world.score(voice).score == 1.0
    assert _runs(world) - before == 2  # the item's original, then the entry
    assert world.score(voice).score == 1.0
    assert _runs(world) - before == 3  # the entry alone: the item is known to this worker
    # another item is another yardstick
    other = ingest(world.tmp / "other", world.backends.dubbing, language="fr").files
    start = _runs(world)
    assert world.score(voice, item=other, language="fr").score == 1.0
    assert _runs(world) - start == 2


def test_a_validators_fault_never_zeroes_a_sound_entry_after_another_entry_failed(counting):
    # an entry whose track the tool falls over on is the entry's failure...
    world = counting
    _failed(world.score(with_first_sample(world.tmp, CRASH, "crash.wav")), ReasonCode.VOICE_TRACK_UNMEASURABLE)
    voice = good_voice(world.tmp)
    assert world.score(voice).score == 1.0
    # ...and then the validator's tool breaks. What the failing entry showed is not kept:
    # a sound entry measured now is refused as the validator's, never zeroed
    main = Path(world.backends.dubbing.measure._package_dir) / "__main__.py"
    main.write_text("import sys\nsys.exit('the tool was killed')\n")
    exc = world.refused(voice)
    assert (exc.status_code, exc.payload["error"]) == (422, "dubbing_measurement_failed")
    assert "the item's own original could not be measured" in exc.payload["detail"]


def test_a_tool_killed_on_the_entrys_runs_never_zeroes_a_sound_entry(counting, monkeypatch):
    # the entry's two runs are killed from outside (memory pressure while a longer track
    # is read), the original in between is not: that is this machine, not the track
    import signal
    import threading

    from vidaio.scoring_worker import dubbing_backend

    world = counting
    voice = good_voice(world.tmp)
    assert world.score(voice).score == 1.0  # the item is known to this worker
    real_popen = dubbing_backend.subprocess.Popen

    def popen(argv, *args, **kwargs):
        process = real_popen(argv, *args, **kwargs)
        if "--entry" in argv:
            threading.Timer(0.05, lambda: process.send_signal(signal.SIGKILL)).start()
        return process

    monkeypatch.setattr(dubbing_backend.subprocess, "Popen", popen)
    exc = world.refused(voice)
    assert (exc.status_code, exc.payload["error"]) == (422, "dubbing_measurement_failed")
    assert "killed" in exc.payload["detail"]


def test_the_workers_own_lost_track_is_the_workers(world, monkeypatch):
    # the canonical track this request wrote is gone when the tool is to read it (another
    # process cleared the worker's scratch): the worker's loss, never "the track is empty"
    measure = world.backends.dubbing.measure
    real = measure.measure

    def lose_it_first(*, voice_track: str, **kwargs: Any):
        Path(voice_track).unlink()
        return real(voice_track=voice_track, **kwargs)

    assert world.score(good_voice(world.tmp)).score == 1.0
    monkeypatch.setattr(measure, "measure", lose_it_first)
    with pytest.raises(MediaToolError, match="canonical voice track was lost before it was measured"):
        world.score(good_voice(world.tmp))


def test_an_original_measured_under_another_runtime_is_refused(world):
    sealed = load_original(read_member(world.item.scoring_path, "original.json", max_bytes=1 << 22))
    stale = {**sealed, "tool": {"version": sealed["tool_version"]}}
    other = with_scoring_member(
        world, "stale", "original.json", original_measurement_bytes(stale, measure_runtime="e" * 64)
    )
    exc = world.refused(good_voice(world.tmp), item=other)
    assert (exc.status_code, exc.payload["error"]) == (422, "dubbing_original_stale")


# --- a FLAC file and the decoder ---------------------------------------------------------
#
# A WAV file never reaches a decoder. A FLAC file does, and whatever happens to the decoder
# on it is laid at the entry's door only after the same decoder has decoded the item's own
# stem and failed on the entry's file a second time. HOW the decoder ended is never read:
# a file can make ffmpeg end with any status, any words, or a signal.


class ScriptedDecoder(WavOnlyDecoder):
    """The test decoder, doing what it is told on the entry's FLAC file: each call takes
    the next outcome (an exception to raise, or ``None`` to "decode" it to the good
    track). ``control`` is what it does on the item's own stem."""

    def __init__(self, *outcomes: BaseException | None, control: BaseException | None = None) -> None:
        self.outcomes = list(outcomes)
        self.control = control
        self.calls: list[str] = []

    def decode(self, source: str, dest: str, *, max_seconds: float, max_bytes: int) -> None:
        self.calls.append("item")
        if self.control is not None:
            raise self.control
        super().decode(source, dest, max_seconds=max_seconds, max_bytes=max_bytes)

    def decode_flac(self, source: str, dest: str, *, bits: int, max_seconds: float, max_bytes: int) -> None:
        self.calls.append("entry")
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if outcome is not None:
            raise outcome
        pcm16_wav(Path(dest), spoken())


def _scripted(tmp_path: Path, *outcomes, control=None) -> tuple[World, ScriptedDecoder, Path]:
    decoder = ScriptedDecoder(*outcomes, control=control)
    world = make_world(tmp_path, decoder=decoder)
    decoder.calls.clear()  # the ingest decoded the item's stems
    entry = tmp_path / "voice.flac"
    entry.write_bytes(flac_bytes())
    return world, decoder, entry


#: every way a decoder can end without a result looks the same to the pipeline
ENDINGS = {
    "refused the input": AudioDecodeError("ffmpeg ended without decoding the file"),
    "was killed by a signal": AudioDecodeError("ffmpeg ended without decoding the file"),
    "never finished": AudioDecodeStalled("no result in 60 s"),
    "wrote past its bound": AudioDecodeTooLarge("output past the bound"),
}


@pytest.mark.parametrize("ending", sorted(ENDINGS))
def test_a_failed_decode_is_the_entrys_after_the_items_own_stem_decoded_and_it_failed_again(tmp_path, ending):
    failure = ENDINGS[ending]
    world, decoder, entry = _scripted(tmp_path, failure, failure)
    failed = world.score(entry)
    code = ReasonCode.VOICE_TRACK_TOO_LONG if ending == "wrote past its bound" else ReasonCode.VOICE_TRACK_UNDECODABLE
    _failed(failed, code)
    # the entry's file, then the item's dialogue stem as proof, then the entry's again
    assert decoder.calls == ["entry", "item", "entry"]
    if ending == "never finished":
        assert "did not finish with it in the time one decode is given, twice" in failed.violations[0].detail
    assert str(world.tmp) not in failed.to_json()


@pytest.mark.parametrize("ending", sorted(ENDINGS))
def test_a_failure_that_does_not_repeat_is_nobodys(tmp_path, ending):
    world, decoder, entry = _scripted(tmp_path, ENDINGS[ending])
    scored = world.score(entry)
    assert scored.gate_passed and scored.score == 1.0
    assert decoder.calls == ["entry", "item", "entry"]


@pytest.mark.parametrize("ending", sorted(ENDINGS))
def test_a_decoder_that_fails_on_the_items_own_stem_says_nothing_about_the_entry(tmp_path, ending):
    world, decoder, entry = _scripted(tmp_path, ENDINGS[ending])
    decoder.control = AudioDecodeError("ffmpeg ended without decoding the file")
    with pytest.raises(MediaToolError, match="failed on the item's own dialogue stem"):
        world.score(entry)
    assert decoder.calls == ["entry", "item"]  # the entry is not tried again: it is the machine


def test_a_flac_stream_that_is_not_what_its_header_says_is_the_entrys(tmp_path):
    world, decoder, entry = _scripted(tmp_path)
    entry.write_bytes(flac_bytes(channels=2))  # says two channels; the stream decodes to one
    _failed(world.score(entry), ReasonCode.VOICE_TRACK_UNDECODABLE)
    # the form is read from the header before any decoder runs
    for name, data, detail in (
        ("r", flac_bytes(rate=44100), "the voice track is at 44100 Hz, not 48000 Hz"),
        ("c", flac_bytes(channels=6), "the voice track has 6 channels; one or two are read"),
        ("b", flac_bytes(bits=20), "20-bit integer samples in FLAC"),
    ):
        decoder.calls.clear()
        (tmp_path / name).write_bytes(data)
        failed = world.score(tmp_path / name)
        _failed(failed, ReasonCode.VOICE_TRACK_FORMAT)
        assert detail in failed.violations[0].detail and decoder.calls == []
    # a length the header states is believed as far as refusing goes
    (tmp_path / "long").write_bytes(flac_bytes(total=48000 * 600))
    _failed(world.score(tmp_path / "long"), ReasonCode.VOICE_TRACK_TOO_LONG)
    assert decoder.calls == []


def _fake_ffmpeg(tmp_path: Path, body: str) -> str:
    """A program that stands where ffmpeg would and ends the way ``body`` says."""
    path = tmp_path / "ffmpeg"
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


#: how a real ffmpeg has been seen to end on files an entry sent
HOW_FFMPEG_ENDS = {
    "a signal": "kill -9 $$",
    "an input/output error, status 251": "echo 'Error opening input: Input/output error' >&2; exit 251",
    "out of memory, status 244": "echo 'Cannot allocate memory' >&2; exit 244",
    "no space left, status 1": "echo 'Error writing trailer: No space left on device' >&2; exit 1",
    "the status of a full disk, silently": "exit 228",
    "invalid data, status 183": "echo 'Invalid data found when processing input' >&2; exit 183",
    "the word killed in its output": "echo 'killed' >&2; exit 1",
    "bytes that are not UTF-8 in its output": "printf '\\377\\376 not text' >&2; exit 1",
}


@pytest.mark.skipif(os.name != "posix", reason="needs a shell")
@pytest.mark.parametrize("how", sorted(HOW_FFMPEG_ENDS))
def test_how_ffmpeg_ended_is_never_read(tmp_path, how):
    # every non-zero ending, a signal included, is the same plain failure: nothing in the
    # status or in what ffmpeg wrote decides whose fault it was (an entry controls both)
    (tmp_path / "in").write_bytes(b"x")
    decoder = FfmpegAudioDecoder(_fake_ffmpeg(tmp_path, HOW_FFMPEG_ENDS[how]), timeout=10.0)
    for call in (
        lambda: decoder.decode_flac(str(tmp_path / "in"), str(tmp_path / "o.wav"), bits=16,
                                    max_seconds=5.0, max_bytes=1 << 20),
        lambda: decoder.decode(str(tmp_path / "in"), str(tmp_path / "o.wav"), max_seconds=5.0, max_bytes=1 << 20),
    ):  # fmt: skip
        with pytest.raises(AudioDecodeError) as caught:
            call()
        assert type(caught.value) is AudioDecodeError and not isinstance(caught.value, MediaToolError)
        assert str(caught.value) == "ffmpeg ended without decoding the file"


@pytest.mark.skipif(os.name != "posix", reason="needs a shell")
def test_a_decode_that_never_ends_and_a_decoder_that_is_not_there(tmp_path):
    (tmp_path / "in").write_bytes(b"x")
    slow = FfmpegAudioDecoder(_fake_ffmpeg(tmp_path, "sleep 30"), timeout=0.3)
    with pytest.raises(AudioDecodeStalled):
        slow.decode_flac(str(tmp_path / "in"), str(tmp_path / "o.wav"), bits=16, max_seconds=5.0, max_bytes=1 << 20)
    # no decoder at all is not a failure on anybody's file
    with pytest.raises(NotConfiguredError):
        FfmpegAudioDecoder(str(tmp_path / "no-ffmpeg")).decode_flac(
            str(tmp_path / "in"), str(tmp_path / "o.wav"), bits=16, max_seconds=5.0, max_bytes=1 << 20
        )


@pytest.mark.skipif(os.name != "posix", reason="needs a shell")
@pytest.mark.parametrize("how", sorted(HOW_FFMPEG_ENDS))
def test_an_ffmpeg_that_dies_on_the_entrys_file_only_costs_the_entry(tmp_path, how):
    # a decoder that decodes the item's own stem and ends badly on the entry's file, in
    # any of the ways above: a packet, score 0. (Each of these endings was once taken for
    # the machine's and answered with a 502, three times, and then the competition halted.)
    good = pcm16_wav(tmp_path / "good.wav", spoken())
    body = (
        'case "$1" in -hide_banner) echo "ffmpeg version test"; exit 0;; esac\n'
        'for a in "$@"; do last=$a; done\n'
        'prev=; input=; kind=\n'
        'for a in "$@"; do\n'
        '  [ "$prev" = "-i" ] && input=$a\n'
        '  [ "$prev" = "-format_whitelist" ] && kind=$a\n'
        '  prev=$a\n'
        'done\n'
        f'if [ "$kind" = "flac" ]; then {HOW_FFMPEG_ENDS[how]}; fi\n'
        'cp "$input" "$last"\n'
    )
    decoder = FfmpegAudioDecoder(_fake_ffmpeg(tmp_path / "bin", body) if (tmp_path / "bin").mkdir() is None else "",
                                 timeout=10.0)  # fmt: skip
    # the item's stems as 48 kHz float files: "decoding" one is copying it
    world = make_world(tmp_path, decoder=decoder)
    entry = tmp_path / "voice.flac"
    entry.write_bytes(flac_bytes())
    failed = world.score(entry)
    _failed(failed, ReasonCode.VOICE_TRACK_UNDECODABLE)
    assert "twice, and decoded the item's own dialogue in between" in failed.violations[0].detail
    assert good.exists()


@pytest.mark.skipif(os.name != "posix", reason="needs a shell")
def test_an_ffmpeg_that_dies_on_everything_is_the_validators(tmp_path):
    working = (
        'case "$1" in -hide_banner) echo "ffmpeg version test"; exit 0;; esac\n'
        'for a in "$@"; do last=$a; done\n'
        'prev=; input=\n'
        'for a in "$@"; do [ "$prev" = "-i" ] && input=$a; prev=$a; done\n'
        'if [ -e "$(dirname "$0")/broken" ]; then kill -9 $$; fi\n'
        'cp "$input" "$last"\n'
    )
    (tmp_path / "bin").mkdir()
    decoder = FfmpegAudioDecoder(_fake_ffmpeg(tmp_path / "bin", working), timeout=10.0)
    world = make_world(tmp_path, decoder=decoder)
    (tmp_path / "bin" / "broken").write_text("the machine is out of memory")
    entry = tmp_path / "voice.flac"
    entry.write_bytes(flac_bytes())
    with pytest.raises(MediaToolError, match="failed on the item's own dialogue stem"):
        world.score(entry)
    # a WAV entry is untouched by all of it: no decoder runs for it
    assert world.score(good_voice(world.tmp)).score == 1.0


# --- never the entry's fault -----------------------------------------------------------


def test_a_worker_under_another_measurement_runtime_refuses(world):
    exc = world.refused(good_voice(world.tmp), measure_runtime="0" * 64)
    assert exc.status_code == 409 and exc.payload["error"] == "dubbing_runtime_mismatch"
    assert exc.payload["measure_runtime"] == world.backends.dubbing.runtime_commitment()


def test_parameters_that_are_not_the_manifests_are_refused(world):
    voice = good_voice(world.tmp)
    assert world.refused(voice, rules="{}").payload["error"] == "dubbing_rules_invalid"
    assert world.refused(voice, rules="not json").payload["error"] == "dubbing_rules_invalid"
    exc = world.refused(voice, language="fr")
    assert (exc.status_code, exc.payload["error"]) == (422, "dubbing_language_mismatch")
    request = world.request(voice)
    for missing in ("language", "rules", "measure_runtime"):
        params = {k: v for k, v in request.params.items() if k != missing}
        with pytest.raises(ScoreRejected) as caught:
            _score_sync(request.model_copy(update={"params": params}), world.config,
                        ScoringConfig(), world.backends, SCORER)  # fmt: skip
        assert caught.value.payload == {"error": "invalid_param", "param": missing, "value": "None"}


def test_an_item_that_does_not_hold_together_is_refused_not_zeroed(world):
    voice = good_voice(world.tmp)
    other = ingest(world.tmp / "other", world.backends.dubbing, language="fr").files
    # the entry was served another script than the one the scorer holds
    mixed = DubbingItemFiles(**{**world.item.__dict__, "served_path": other.served_path,
                                "served_sha256": other.served_sha256})  # fmt: skip
    exc = world.refused(voice, item=mixed)
    assert (exc.status_code, exc.payload["error"], exc.payload["field"]) == (
        422, "dubbing_item_unusable", "miner_input"
    )  # fmt: skip
    assert "script.json differs" in exc.payload["detail"]
    # a scoring bundle that holds a file of the other side
    files = extract_members(world.item.scoring_path, world.tmp / "x")
    write_float_wav(world.tmp / "mix.wav", tone(1.0, rate=48000))
    digest, _size = write_bundle(world.tmp / "wrong.tar", {**files, "mix.wav": world.tmp / "mix.wav"})
    wrong = DubbingItemFiles(**{**world.item.__dict__, "scoring_path": world.tmp / "wrong.tar",
                                "scoring_sha256": digest})  # fmt: skip
    exc = world.refused(voice, item=wrong)
    assert (exc.payload["error"], exc.payload["field"]) == ("dubbing_item_unusable", "reference")
    assert "mix.wav does not belong here" in exc.payload["detail"]
    # something that is not a bundle at all
    (world.tmp / "not.tar").write_bytes(b"x" * 2048)
    broken = DubbingItemFiles(**{**world.item.__dict__, "scoring_path": world.tmp / "not.tar",
                                 "scoring_sha256": sha256_of(world.tmp / "not.tar")})  # fmt: skip
    assert world.refused(voice, item=broken).payload["error"] == "dubbing_item_unusable"


def test_rules_that_apply_to_no_line_of_the_item_are_refused_whatever_the_entry(world):
    # words asked of the wordless line only: neither the original nor an entry has words
    # there. What rules can be applied to is decided by the item, so every entry gets
    # the same answer (and such rules never pass the ingest; these arrive with a request)
    nothing = DubbingRules(
        aspects=(AspectRule(name="top", lines="nonverbal", checks=(LineCheck(value="words.sim", min=0.5),)),),
        track=RULES.track,
    )
    for voice in (good_voice(world.tmp), write_voice(world.tmp / "s.wav", np.zeros(6 * 48000, dtype=np.float32))):
        exc = world.refused(voice, rules=nothing.model_dump_json())
        assert (exc.status_code, exc.payload["error"]) == (422, "dubbing_unscorable")
        assert "no aspect applies" in exc.payload["detail"]


def test_a_worker_without_the_tool_says_so(world):
    plain = ScoringBackends(**{**world.backends.__dict__, "dubbing": None})
    with pytest.raises(NotConfiguredError, match="dubbing measurement backend"):
        _score_sync(world.request(good_voice(world.tmp)), world.config, ScoringConfig(), plain, SCORER)


async def test_over_http_what_an_entry_can_send_never_answers_as_the_validators_fault(world):
    # through the worker's real /score: a 500 or a 422 here is retried by the authority
    # and then halts the competition for everybody, so none of these may be one
    x = spoken()
    x[1000] = np.nan
    stereo = np.stack([spoken(), spoken()], axis=1)
    stereo[10] = [3e38, 3e38]
    tracks = {
        "one sample that is not a number": _raw_float_wav(world.tmp / "nan.wav", x),
        "one frame far outside the range": _raw_float_wav(world.tmp / "huge.wav", stereo),
        "nothing at all": write_voice(world.tmp / "silent.wav", np.zeros(6 * 48000, dtype=np.float32)),
        "a track the tool falls over on": with_first_sample(world.tmp, CRASH, "crash.wav"),
        "not a sound file": (world.tmp / "junk.bin"),
    }
    tracks["not a sound file"].write_bytes(b"junk" * 500)
    app = create_app(world.config, world.backends)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker") as client:
        for what, voice in tracks.items():
            answer = await client.post("/score", json=world.request(voice).model_dump())
            assert answer.status_code == 200, (what, answer.text)
            packet = ItemScore.from_json(answer.json()["item_score_json"])
            assert packet.track == "dubbing", what
        ok = await client.post("/score", json=world.request(good_voice(world.tmp)).model_dump())
        assert ItemScore.from_json(ok.json()["item_score_json"]).score == 1.0
        wrong = world.request(good_voice(world.tmp), measure_runtime="0" * 64)
        refused = await client.post("/score", json=wrong.model_dump())
        assert refused.status_code == 409
        assert refused.json()["detail"]["error"] == "dubbing_runtime_mismatch"
        # the worker says which measurement runtime a manifest has to anchor for it
        health = (await client.get("/healthz")).json()
        assert health["dubbing_runtime"] == {
            "digest": world.backends.dubbing.runtime_commitment(),
            "attestation": world.backends.dubbing.runtime_attestation(),
        }
        assert "dubbing" not in str(health["runtime_commitment"])
    plain = create_app(world.config, ScoringBackends(**{**world.backends.__dict__, "dubbing": None}))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=plain), base_url="http://worker") as client:
        missing = await client.post("/score", json=world.request(good_voice(world.tmp)).model_dump())
        assert missing.status_code == 501
        # a worker that does not score dubbing has the health body it always had
        assert "dubbing_runtime" not in (await client.get("/healthz")).json()


def test_the_scratch_a_request_took_is_given_back(world):
    world.score(good_voice(world.tmp))
    world.score(with_first_sample(world.tmp, CRASH, "crash.wav"))
    junk = world.tmp / "junk"
    junk.write_bytes(b"junk" * 100)
    world.score(junk)
    assert list(world.config.work_dir.iterdir()) == []


# --- with the pinned ffmpeg ------------------------------------------------------------


@pytest.fixture()
def real(tmp_path: Path) -> World:
    return make_world(tmp_path, decoder=FfmpegAudioDecoder(FFMPEG or "ffmpeg", timeout=60.0), rate=44100)


@requires_ffmpeg
@pytest.mark.parametrize("bits", [16, 24])
def test_a_flac_track_scores_exactly_as_the_wav_it_was_made_from(real, bits):
    # FLAC is lossless: the canonical track of the FLAC file is the canonical track of
    # the PCM file, sample for sample, so the two packets differ in nothing measured
    mono = spoken()
    wav = real.tmp / "voice.wav"
    codec = {16: "pcm_s16le", 24: "pcm_s24le"}[bits]
    assert encode(write_voice(real.tmp / "float.wav", mono), wav, "-c:a", codec) is not None
    flac = encode(wav, real.tmp / "voice.flac", "-c:a", "flac")
    if flac is None:
        pytest.skip("this ffmpeg build has no FLAC encoder")
    from_wav, from_flac = real.score(wav), real.score(flac)
    assert from_wav.gate_passed and from_wav.score == 1.0
    assert from_flac.metrics["dub_voice_sha256"] == from_wav.metrics["dub_voice_sha256"]
    assert from_flac.breakdown == from_wav.breakdown
    assert from_flac.to_json() == real.score(flac).to_json()
    # stereo FLAC: the average of its channels
    stereo = real.tmp / "stereo.wav"
    write_float_wav(real.tmp / "sf.wav", np.stack([mono, mono], axis=1))
    assert encode(real.tmp / "sf.wav", stereo, "-c:a", codec) is not None
    both = real.score(encode(stereo, real.tmp / "stereo.flac", "-c:a", "flac"))
    assert both.metrics["dub_voice_channels"] == 2 and both.breakdown == from_wav.breakdown


@requires_ffmpeg
def test_nothing_is_resampled_and_no_lossy_codec_is_decoded(real):
    # the forms whose samples are the same numbers on every machine, and no other
    mono = bursts(LINES, rate=44100, only={0, 1, 3})
    at_44 = write_voice(real.tmp / "44.wav", mono, 44100)
    failed = real.score(at_44)
    _failed(failed, ReasonCode.VOICE_TRACK_FORMAT)
    assert failed.violations[0].detail == "the voice track is at 44100 Hz, not 48000 Hz"
    good = write_voice(real.tmp / "good.wav", spoken())
    for args, name in ((("-c:a", "libmp3lame", "-b:a", "192k"), "v.mp3"), (("-c:a", "aac"), "v.m4a"),
                       (("-c:a", "libvorbis"), "v.ogg"), (("-c:a", "libopus"), "v.webm"),
                       (("-c:a", "pcm_s16le"), "v.mkv"), (("-c:a", "flac", "-ar", "44100"), "v44.flac")):  # fmt: skip
        encoded = encode(good, real.tmp / name, *args)
        if encoded is None:
            continue  # this ffmpeg build has no such encoder
        _failed(real.score(encoded), ReasonCode.VOICE_TRACK_FORMAT)


@requires_ffmpeg
async def test_over_http_no_file_an_entry_can_send_is_answered_as_the_validators_fault(real):
    # the worker's real /score with the real ffmpeg: every one of these is answered 200
    # with a packet. A 5xx or a 422 here is retried by the authority and then halts the
    # competition for everybody (a Matroska file cut at 100 bytes once did exactly that)
    app = create_app(real.config, real.backends)
    seen: dict[str, str] = {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker") as client:
        files = hostile_files(real.tmp)
        assert "flac-cut-100" in files, "the tests of hostile files need ffmpeg's FLAC encoder"
        for name, (path, accepted) in files.items():
            answer = await client.post("/score", json=real.request(path).model_dump())
            assert answer.status_code == 200, (name, answer.status_code, answer.text[:300])
            packet = ItemScore.from_json(answer.json()["item_score_json"])
            outcome = packet.violations[0].code.value if packet.violations else "scored"
            assert outcome in accepted, (name, outcome)
            assert str(real.tmp) not in answer.json()["item_score_json"], name
            seen[name] = outcome
        # the worker is none the worse for any of it
        ok = await client.post("/score", json=real.request(good_voice(real.tmp)).model_dump())
        assert ItemScore.from_json(ok.json()["item_score_json"]).score == 1.0
    # the FLAC decoder was really reached by some of them, and failed twice on them
    assert "VOICE_TRACK_UNDECODABLE" in seen.values() or "VOICE_TRACK_EMPTY" in seen.values()
    assert list(real.config.work_dir.iterdir()) == []


@requires_ffmpeg
def test_a_flac_track_that_changes_its_rate_part_way_is_not_resampled(real):
    # frames at 48 kHz, then frames at 44.1 kHz: a decoder would resample the second part
    # silently, and two CPUs may do that differently. The decode refuses the change
    good = pcm16_wav(real.tmp / "good.wav", spoken())
    at_48 = encode(good, real.tmp / "48.flac", "-c:a", "flac")
    at_44 = encode(good, real.tmp / "44.flac", "-c:a", "flac", "-ar", "44100")
    stereo = encode(good, real.tmp / "st.flac", "-c:a", "flac", "-ac", "2")
    if None in (at_48, at_44, stereo):
        pytest.skip("this ffmpeg build has no FLAC encoder")
    for name, data in (("rate", flac_spliced(at_48.read_bytes(), at_44.read_bytes())),
                       ("channels", flac_spliced(at_48.read_bytes(), stereo.read_bytes()))):  # fmt: skip
        path = real.tmp / f"switch-{name}.flac"
        path.write_bytes(data)
        failed = real.score(path)
        _failed(failed, ReasonCode.VOICE_TRACK_UNDECODABLE)
        assert failed.to_json() == real.score(path).to_json()
    assert "-reinit_filter" in voice_track_recipe()["flac"]


@requires_ffmpeg
def test_a_flac_track_with_heavy_tags_is_refused_before_any_decode(real):
    good = pcm16_wav(real.tmp / "good.wav", spoken())
    flac = encode(good, real.tmp / "v.flac", "-c:a", "flac")
    if flac is None:
        pytest.skip("this ffmpeg build has no FLAC encoder")
    # a few tags are what encoders write: read as usual
    light = real.tmp / "light.flac"
    light.write_bytes(flac_with_comments(flac.read_bytes(), 50))
    assert real.score(light).score == 1.0
    # thousands are not: refused from the header, the decoder never runs on them
    heavy = real.tmp / "heavy.flac"
    heavy.write_bytes(flac_with_comments(flac.read_bytes(), 5000))
    failed = real.score(heavy)
    _failed(failed, ReasonCode.VOICE_TRACK_FORMAT)
    assert "KiB of FLAC tags or pictures" in failed.violations[0].detail
    # padding and a seek table of any size are skipped by a decoder: read as usual
    blocks, frames = flac_blocks(flac.read_bytes())
    padded = real.tmp / "padded.flac"
    padded.write_bytes(flac_assemble([blocks[0], [1, bytes(1 << 20)], [3, bytes(18 * 4096)]], frames))
    assert real.score(padded).score == 1.0


@requires_ffmpeg
def test_the_ffmpeg_build_is_part_of_the_measurement_runtime(real):
    identity = real.backends.dubbing.decoder.identity()
    assert identity["tool"] == "ffmpeg" and identity["version"].startswith("ffmpeg version")
    assert len(identity["build_sha256"]) == 64
    assert real.backends.dubbing.runtime_attestation()["decoder"] == identity
    # the same tool behind another decoder is another runtime
    other = real.backends.dubbing.__class__(measure=real.backends.dubbing.measure, decoder=WavOnlyDecoder())
    assert other.runtime_commitment() != real.backends.dubbing.runtime_commitment()


@requires_ffmpeg
def test_with_ffmpeg_the_entrys_failures_have_the_same_reasons(real):
    junk = real.tmp / "junk"
    junk.write_bytes(b"\x00\x01\x02 not sound" * 200)
    first = real.score(junk)
    _failed(first, ReasonCode.VOICE_TRACK_FORMAT)
    assert first.to_json() == real.score(junk).to_json() and str(real.tmp) not in first.to_json()
    # a list that names the item's own dialogue stem instead of holding sound
    trick = real.tmp / "trick.wav"
    trick.write_text("ffconcat version 1.0\nfile dialogue.wav\n")
    _failed(real.score(trick), ReasonCode.VOICE_TRACK_FORMAT)
    limit = decode_limit_seconds(CLIP_SECONDS)
    long = write_voice(real.tmp / "long.wav", np.zeros(int((limit + 3) * 48000), dtype=np.float32))
    _failed(real.score(long), ReasonCode.VOICE_TRACK_TOO_LONG)
    long_flac = encode(long, real.tmp / "long.flac", "-c:a", "flac", "-sample_fmt", "s16")
    if long_flac is not None:
        _failed(real.score(long_flac), ReasonCode.VOICE_TRACK_TOO_LONG)
    write_float_wav(real.tmp / "wide.wav", np.zeros((48000, 6), dtype=np.float32))
    _failed(real.score(real.tmp / "wide.wav"), ReasonCode.VOICE_TRACK_FORMAT)
    # a float file with a sample that is not a number
    x = spoken()
    x[1000] = np.nan
    _failed(real.score(_raw_float_wav(real.tmp / "nan.wav", x)), ReasonCode.VOICE_TRACK_NOT_FINITE)
