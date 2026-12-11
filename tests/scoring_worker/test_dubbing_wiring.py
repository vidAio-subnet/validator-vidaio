"""The shipped worker's dubbing wiring: ``real_backends`` with the ``dubbing`` section of
the worker's config set, which is how the track is switched on in production. The tool is
the stand-in (the wiring's own defaults point at the vendored tool, which needs its
models); the decoder is the real ffmpeg, as shipped."""

from __future__ import annotations

import functools
import sys
from pathlib import Path

import httpx
import numpy as np

from tests.scoring_worker.conftest import FFMPEG, FFPROBE, requires_media_tools
from tests.scoring_worker.dubbing_support import (
    LINES,
    RULES,
    bursts,
    ingest,
    score_params,
    sha256_of,
    stand_in_lock,
    stand_in_models,
    stand_in_package,
)
from vidaio.scoring import ItemScore
from vidaio.scoring.dubbing_audio import write_float_wav
from vidaio.scoring_worker import ScoringWorkerConfig, create_app
from vidaio.scoring_worker import service as worker_service
from vidaio.scoring_worker.config import DubbingWorkerConfig
from vidaio.scoring_worker.dubbing_backend import SubprocessDubbingBackend
from vidaio.scoring_worker.dubbing_pipeline import DubbingScoring, FfmpegAudioDecoder
from vidaio.scoring_worker.service import real_backends
from vidaio.services.protocol import ScoreRequest

pytestmark = requires_media_tools


def _config(tmp_path: Path, **dubbing) -> ScoringWorkerConfig:
    return ScoringWorkerConfig(
        work_dir=tmp_path / "work",
        ffmpeg_path=FFMPEG,
        ffprobe_path=FFPROBE,
        request_timeout=120.0,
        subprocess_timeout=60.0,
        dubbing=DubbingWorkerConfig(python=sys.executable, models=str(stand_in_models(tmp_path)),
                                    threads=3, **dubbing),  # fmt: skip
    )


def _stand_in_tool(monkeypatch, tmp_path: Path, *, lock: Path | None = None) -> None:
    """Have the wiring build its backend on the stand-in instead of the vendored tool."""
    monkeypatch.setattr(
        worker_service,
        "SubprocessDubbingBackend",
        functools.partial(
            SubprocessDubbingBackend,
            package_dir=stand_in_package(tmp_path),
            lock_file=lock if lock is not None else stand_in_lock(tmp_path),
            poll_seconds=0.05,
        ),
    )


def _request(item, voice: Path, backends) -> dict:
    return ScoreRequest(
        track="dubbing",
        challenge_id="chal-dubbing-wiring",
        item_id=item.served_sha256,
        miner_hotkey="hk-dubbing",
        reference_path=str(item.scoring_path),
        reference_digest=sha256_of(item.scoring_path),
        miner_input_path=str(item.served_path),
        miner_input_digest=sha256_of(item.served_path),
        output_path=str(voice),
        output_digest=sha256_of(voice),
        params=score_params(backends),
    ).model_dump()


async def test_the_shipped_worker_scores_dubbing_once_its_config_names_the_tool(tmp_path, monkeypatch):
    _stand_in_tool(monkeypatch, tmp_path)
    config = _config(tmp_path)
    backends = real_backends(config)

    # what the wiring built: the subprocess backend with the config's settings, and the
    # pinned ffmpeg as the decoder
    dubbing = backends.dubbing
    assert isinstance(dubbing, DubbingScoring) and isinstance(dubbing.decoder, FfmpegAudioDecoder)
    attestation = dubbing.runtime_attestation()
    assert attestation["measure"]["threads"]["count"] == 3
    # the time settings of the config reach the tool's backend and the request budget
    assert dubbing.run_seconds(60.0, 10) == 300.0 + 120.0 * 10 + 5.0 * 60.0
    assert dubbing.request_budget_seconds(60.0, 10) == 300.0 + 4 * dubbing.run_seconds(60.0, 10)
    assert dubbing.ingest_original_max_share == 0.3
    assert attestation["decoder"]["tool"] == "ffmpeg"
    assert attestation["decoder"] == FfmpegAudioDecoder(FFMPEG, timeout=60.0).identity()
    # the other tracks' identity is what it is without the section
    plain = real_backends(config.model_copy(update={"dubbing": None}))
    assert plain.dubbing is None
    assert plain.versions == backends.versions
    assert plain.runtime_attestation == backends.runtime_attestation

    # and it scores: an item brought in by this worker (its stems at another sample
    # rate, which the real decoder reads), a stereo entry
    item = ingest(tmp_path / "item", dubbing, rate=44100).files
    mono = bursts(LINES, rate=48000, only={0, 1, 3})
    voice = tmp_path / "voice.wav"
    write_float_wav(voice, np.stack([mono, mono], axis=1))
    app = create_app(config, backends)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker") as client:
        answer = await client.post("/score", json=_request(item, voice, backends))
        assert answer.status_code == 200, answer.text
        packet = ItemScore.from_json(answer.json()["item_score_json"])
        assert packet.track == "dubbing" and packet.gate_passed and packet.score == 1.0
        assert packet.breakdown.measure_runtime == dubbing.runtime_commitment()
        assert packet.backend_versions == dict(backends.versions)
        health = (await client.get("/healthz")).json()
        assert health["dubbing_runtime"] == {"digest": dubbing.runtime_commitment(), "attestation": attestation}
        assert "dubbing" not in str(health["runtime_commitment"])
    assert RULES.aspects  # the rules the request carried are the tests' own


async def test_a_tool_that_cannot_be_identified_leaves_the_other_tracks_as_they_are(tmp_path, monkeypatch):
    # the shipped tool before its lock file exists: the worker starts, says why it will
    # not score dubbing, and refuses a dubbing request as "not configured"
    _stand_in_tool(monkeypatch, tmp_path, lock=tmp_path / "no.lock")
    config = _config(tmp_path)
    backends = real_backends(config)  # does not raise
    assert backends.dubbing is not None
    plain = real_backends(config.model_copy(update={"dubbing": None}))
    assert plain.versions == backends.versions

    # an item this worker could have been sent (made by a worker that has its lock)
    _stand_in_tool(monkeypatch, tmp_path / "locked")
    locked = real_backends(_config(tmp_path / "locked"))
    item = ingest(tmp_path / "item", locked.dubbing).files
    voice = tmp_path / "voice.wav"
    write_float_wav(voice, bursts(LINES, rate=48000, only={0, 1, 3}))
    app = create_app(config, backends)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker") as client:
        health = await client.get("/healthz")
        assert list(health.json()["dubbing_runtime"]) == ["error"]
        assert "there is no lock file" in health.json()["dubbing_runtime"]["error"]
        assert health.json()["runtime_commitment"]["attestation"] == backends.runtime_attestation
        refused = await client.post("/score", json=_request(item, voice, locked))
        assert refused.status_code == 501, refused.text
        assert "there is no lock file" in refused.text
