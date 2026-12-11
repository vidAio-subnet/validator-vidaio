"""What the scoring client sends for a dubbing item: the manifest's values and nothing
else. And how long it waits for the answer: by the lines of the item's script and the
length of its clip."""

from __future__ import annotations

import sqlite3

import httpx
import pytest

from tests.scoring.dubbing_items import CLIP_SECONDS, LINES, make_item
from vidaio.competition.manifest import DubbingCompetition
from vidaio.competition.orchestrator.config import OrchestratorConfig
from vidaio.competition.orchestrator.scoring_client import (
    DUBBING_TIMEOUT_BASE_SECONDS,
    DUBBING_TIMEOUT_PER_CLIP_SECOND,
    DUBBING_TIMEOUT_PER_LINE,
    HttpScoringClient,
    ScoringClientError,
    dubbing_score_params,
    dubbing_scoring_timeout,
)
from vidaio.scoring.dubbing_formula import DubbingRules, rules_json
from vidaio.scoring.dubbing_item import bundle_clip_seconds, bundle_item_size
from vidaio.scoring_worker.config import DubbingWorkerConfig
from vidaio.scoring_worker.dubbing_pipeline import RUNS_PER_REQUEST


def test_the_scoring_parameters_come_from_the_manifests_dubbing_block():
    rules = DubbingRules.model_validate(
        {
            "aspects": [{"name": "words", "checks": [{"value": "words.sim", "min": 0.8}]}],
            "track": {"max_length_difference_seconds": 0.05, "max_speech_outside_lines_seconds": 0.5},
        }
    )
    block = DubbingCompetition(
        rules=rules,
        languages=("es", "fr"),
        measure_runtime="c" * 64,
        original_max_failed_share=0.1,
        audit_tolerances={"voice.own": 0.001},
    )
    # the worker gets what decides a score: nothing of how an audit compares
    assert dubbing_score_params(block, 1) == {
        "language": "fr",
        "rules": rules_json(rules),
        "measure_runtime": "c" * 64,
    }
    for bad in (2, -1):
        with pytest.raises(ScoringClientError, match="no dubbing language"):
            dubbing_score_params(block, bad)
    with pytest.raises(ScoringClientError):
        dubbing_score_params(None, 0)


def _client(tmp_path, **kwargs) -> HttpScoringClient:
    return HttpScoringClient(
        "http://scoring.test", sqlite3.connect(":memory:"), inputs_dir=tmp_path, outputs_dir=tmp_path,
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
        allow_noncanonical_runtime_for_report_or_tests=True, **kwargs,
    )  # fmt: skip


def test_the_time_a_dubbing_call_is_given_follows_the_lines_and_the_clip(tmp_path):
    # a fixed part, a number of seconds per line of the script (the tool works line by
    # line: its time follows the lines far more than the seconds) and one per second of clip
    assert (DUBBING_TIMEOUT_BASE_SECONDS, DUBBING_TIMEOUT_PER_LINE, DUBBING_TIMEOUT_PER_CLIP_SECOND) == (
        1600.0, 480.0, 20.0,
    )  # fmt: skip
    assert dubbing_scoring_timeout(0, 0) == 1600.0
    assert dubbing_scoring_timeout(60, 10) == 1600.0 + 4800.0 + 1200.0
    assert dubbing_scoring_timeout(60, 10, base_seconds=100.0, per_line=1.0, per_clip_second=10.0) == 710.0
    # the orchestrator's settings are those three numbers, beside the one every other
    # track's call keeps
    config = OrchestratorConfig()
    assert config.dubbing_scoring_timeout_base_seconds == DUBBING_TIMEOUT_BASE_SECONDS
    assert config.dubbing_scoring_timeout_per_line == DUBBING_TIMEOUT_PER_LINE
    assert config.dubbing_scoring_timeout_per_clip_second == DUBBING_TIMEOUT_PER_CLIP_SECOND
    assert config.scoring_timeout_seconds == 1900.0


def test_the_orchestrator_waits_longer_than_the_worker_takes():
    # the worker gives one request its fixed part and four runs of the tool; the
    # orchestrator's wait for an item of any size is that and a margin, so a slow
    # request is answered by the worker and never cut off by the caller
    worker = DubbingWorkerConfig(python="python", models="models")
    for clip, lines in ((6.0, 4), (83.0, 23), (300.0, 60), (600.0, 5)):
        run = (
            worker.timeout_base_seconds + worker.timeout_per_line * lines
            + worker.timeout_per_clip_second * clip
        )  # fmt: skip
        if run > worker.timeout_seconds:
            continue  # past the cap the worker stops a run earlier than its sum
        request = worker.request_base_seconds + RUNS_PER_REQUEST * run
        assert dubbing_scoring_timeout(clip, lines) == request + 100.0


def test_the_items_size_is_read_from_the_items_own_bundle(tmp_path):
    item = make_item(tmp_path, per_speaker=True)
    # either bundle says how long the clip is and how many lines its script has
    assert bundle_clip_seconds(item.scoring_path) == CLIP_SECONDS
    assert bundle_clip_seconds(item.served_path) == CLIP_SECONDS
    assert bundle_item_size(item.scoring_path) == (CLIP_SECONDS, len(LINES))
    assert bundle_item_size(item.served_path) == (CLIP_SECONDS, len(LINES))
    client = _client(tmp_path, timeout_seconds=123.0)
    assert client.dubbing_timeout_seconds(item.scoring_path) == (
        1600.0 + 480.0 * len(LINES) + 20.0 * CLIP_SECONDS
    )
    tuned = _client(
        tmp_path, dubbing_timeout_base_seconds=50.0, dubbing_timeout_per_line=1.0,
        dubbing_timeout_per_clip_second=2.0,
    )  # fmt: skip
    assert tuned.dubbing_timeout_seconds(item.scoring_path) == 62.0 + len(LINES)
    # a file that is not a bundle gets the client's one timeout: the worker refuses
    # such an item at once, and nothing waits for hours on it
    (tmp_path / "junk").write_bytes(b"not a bundle" * 100)
    assert client.dubbing_timeout_seconds(tmp_path / "junk") == 123.0
    assert client.dubbing_timeout_seconds(tmp_path / "missing") == 123.0
    for bad in (tmp_path / "junk", tmp_path / "missing"):
        with pytest.raises((ValueError, OSError)):
            bundle_clip_seconds(bad)
    # the client's own timeout, which every other track's call uses, is untouched
    assert client._client.timeout == httpx.Timeout(123.0)


def test_the_wait_relation_is_checked_where_both_configurations_are_known():
    from vidaio.competition.orchestrator.scoring_client import dubbing_timeouts_problem

    worker = DubbingWorkerConfig(python="python", models="models")
    assert dubbing_timeouts_problem(OrchestratorConfig(), worker) is None
    slower = worker.model_copy(update={"timeout_per_line": 200.0})
    problem = dubbing_timeouts_problem(OrchestratorConfig(), slower)
    assert problem is not None and "dubbing_scoring_timeout_per_line 480.0 < 800.0" in problem
    raised = OrchestratorConfig(dubbing_scoring_timeout_per_line=800.0)
    assert dubbing_timeouts_problem(raised, slower) is None
