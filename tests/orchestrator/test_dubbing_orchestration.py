"""A dubbing competition through the orchestrator itself: the item's two bundles are
registered against their commitment, a contender's voice track comes back from the
sandbox, the scoring client asks the worker with the manifest's parameters, and the
orchestrator persists the packet inside an audit bundle that binds the item's language.

The worker is the real scoring SERVICE (its app, its own mapping of what went wrong to
an HTTP status) on the stand-in measurement tool, with the real ffmpeg where there is
one; the sandbox is a fake that returns whatever file an entry returns. So what the
orchestrator does with an answer is tried on the answers the service really gives: a
file an entry sends must never stop a competition, and a fault of the validator's own
must never be written down as an entry's score. Nothing here needs Docker.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import pytest

from orchestrator_support import (
    COMMITMENT_ROOT,
    CONTENDER_SHAS,
    FINALIZATION,
    M,
    START,
    T0,
    FakeRunner,
    build_manifest,
    client_conn,
    enroll,
    events_of,
    make_raw_config,
    phase,
)
from tests.scoring_worker.dubbing_support import (
    FFMPEG,
    LINES,
    RULES,
    OtherReading,
    bursts,
    dubbing_backends,
    hostile_files,
    ingest,
)
from vidaio.audit import ArtifactRef, LifecycleStage, canonical_json_bytes
from vidaio.competition import dubbing_item_commitment
from vidaio.competition import repository as repo
from vidaio.competition.interfaces import BatchItem, BatchOutput
from vidaio.competition.manifest import ManifestBoundsError
from vidaio.competition.orchestrator import HttpScoringClient, Orchestrator
from vidaio.competition.orchestrator import persistence as pers
from vidaio.competition.runners import LocalRepoProvider
from vidaio.competition.states import Phase
from vidaio.scoring import ItemScore, ScoringConfig
from vidaio.scoring.dubbing_audio import write_float_wav
from vidaio.scoring.dubbing_formula import DubbingBreakdown, rules_json
from vidaio.scoring_worker import ScoringWorkerConfig, create_app, effective_scorer_version
from vidaio.scoring_worker.dubbing_pipeline import DubbingScoring, FfmpegAudioDecoder
from vidaio.services.protocol import (
    SCORER_RUNTIME_BACKEND_PREFIX,
    SCORER_RUNTIME_COMMITMENT_SCHEMA,
    ScoreRequest,
)

COMPETITION_ID = "comp-dubbing-orch"
RESULT_RULES = {"crown_margin": 0.05, "crown_min_score": 0.70, "podium_min_score": 0.30}
CRASH = 0.123456  # the first sample that makes the stand-in tool fall over


class Worker:
    """The scoring worker's own service, in process, behind the HTTP the scoring client
    speaks. Nothing is answered for it: every status and every body is the app's."""

    def __init__(self, tmp_path: Path) -> None:
        self.config = ScoringWorkerConfig(backend="fake", work_dir=tmp_path / "scorer-work",
                                          request_timeout=120.0)  # fmt: skip
        self.attestation = {
            "schema": SCORER_RUNTIME_COMMITMENT_SCHEMA,
            "payout_backends": {"probe": "role-keyed-fake/1"},
        }
        digest = hashlib.sha256(canonical_json_bytes(self.attestation)).hexdigest()
        # the real decoder where the machine has one: an entry's FLAC file reaches it
        decoder = FfmpegAudioDecoder(FFMPEG, timeout=60.0) if FFMPEG else None
        self.backends = replace(
            dubbing_backends(tmp_path / "tool", decoder=decoder),
            versions={**self.attestation["payout_backends"],
                      "runtime": SCORER_RUNTIME_BACKEND_PREFIX + digest},
            runtime_attestation=self.attestation,
        )  # fmt: skip
        self.scorer_version = effective_scorer_version(
            self.config, ScoringConfig(), runtime_attestation=self.attestation
        )
        self.measure_runtime = self.backends.dubbing.runtime_commitment()
        self.requests: list[ScoreRequest] = []
        #: (HTTP status, "packet" or the service's typed error) of every /score answer
        self.answers: list[tuple[int, str]] = []

    def _ask(self, request: httpx.Request) -> httpx.Response:
        """The request through the service app (built from the worker's backends as
        they are now), on a loop of its own."""
        app = create_app(self.config, self.backends)

        async def go() -> httpx.Response:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://scoring.test"
            ) as client:
                return await client.request(
                    request.method, request.url.path, content=request.content,
                    headers={"content-type": "application/json"},
                )  # fmt: skip

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, go()).result()

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            answer = self._ask(request)
            if request.url.path == "/score":
                self.requests.append(ScoreRequest.model_validate_json(request.content))
                if answer.status_code == 200:
                    self.answers.append((200, "packet"))
                else:
                    detail = answer.json().get("detail")
                    error = detail.get("error") if isinstance(detail, dict) else str(detail)
                    self.answers.append((answer.status_code, str(error)))
            return httpx.Response(
                answer.status_code, content=answer.content,
                headers={"content-type": answer.headers.get("content-type", "application/json")},
            )  # fmt: skip

        return httpx.MockTransport(handler)


class LateClient:
    """The real HTTP scoring client, built once the orchestrator's database exists."""

    def __init__(self, worker: Worker) -> None:
        self.worker = worker
        self.conn = None  # the orchestrator fixture's convention: assigned afterwards
        self.inputs_dir: Path | None = None
        self.outputs_dir: Path | None = None
        self._client: HttpScoringClient | None = None

    def _real(self) -> HttpScoringClient:
        if self._client is None:
            self._client = HttpScoringClient(
                "http://scoring.test", self.conn, inputs_dir=self.inputs_dir,
                outputs_dir=self.outputs_dir, transport=self.worker.transport(),
                allow_noncanonical_runtime_for_report_or_tests=True,
            )  # fmt: skip
        return self._client

    def scorer_identity(self) -> str:
        return self._real().scorer_identity()

    def expected_backend_versions(self) -> dict[str, str]:
        return self._real().expected_backend_versions()

    def dubbing_runtime(self) -> dict[str, Any]:
        return self._real().dubbing_runtime()

    def score_item(self, competition_id, contender_id, item: BatchItem, output: BatchOutput):
        return self._real().score_item(competition_id, contender_id, item, output)


def voice_file(tmp_path: Path, samples) -> bytes:
    """A voice track as the bytes an entry writes: 48 kHz float WAV."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_float_wav(tmp_path / "voice.wav", samples)
    return (tmp_path / "voice.wav").read_bytes()


def image_of(hotkey: str) -> str:
    """The image the fake sandbox builds for a contender: how it knows whose turn it is."""
    return FakeRunner.digest_for(CONTENDER_SHAS[hotkey][1])


class EntryRunner(FakeRunner):
    """A sandbox that returns each entry's own file for every item: the entry's "dub",
    whatever bytes those are."""

    def __init__(self, outputs_dir: Path, files: Mapping[str, bytes]) -> None:
        super().__init__(outputs_dir)
        self.files = {image_of(hotkey): data for hotkey, data in files.items()}
        self.seen_inputs: list[str] = []

    def run_batch(self, image_digest: str, items: Sequence[BatchItem], batch_index: int):
        self.batch_calls.append((image_digest, batch_index))
        data = self.files[image_digest]
        outputs = []
        for item in items:
            self.seen_inputs.append(item.input_sha256)
            digest = hashlib.sha256(data).hexdigest()
            (self.outputs_dir / digest).write_bytes(data)
            outputs.append(BatchOutput(item_id=item.item_id, output_sha256=digest,
                                       output_bytes=len(data), wall_seconds=0.01))  # fmt: skip
        return outputs


def _orchestrator(tmp_path: Path, worker: Worker, repos, files: Mapping[str, bytes], *,
                  enabled: bool = True) -> Orchestrator:  # fmt: skip
    raw = make_raw_config(tmp_path)
    raw["competition"]["dubbing_enabled"] = enabled
    client = LateClient(worker)
    orch = Orchestrator(
        raw,
        runner=EntryRunner(Path(raw["orchestrator"]["work_dir"]) / "outputs", files),
        scoring_client=client,
        repo_provider=LocalRepoProvider(repos),
    )
    client.conn = client_conn(orch.core.db_path)
    client.inputs_dir, client.outputs_dir = orch.inputs_dir, orch.outputs_dir
    return orch


def _manifest(worker: Worker, item) -> Any:
    return build_manifest(
        COMPETITION_ID,
        track="dubbing",
        scoring_version=worker.scorer_version,
        scoring_factors={"quality": 1.0, "cost_efficiency": 0.0, "length_coverage": 0.0},
        sealed_vmaf_variants=[90.0],
        evaluation_batch_size={"min": 1, "max": 1},
        result_rules=RESULT_RULES,
        evaluation_item_commitments=[
            dubbing_item_commitment(
                competition_id=COMPETITION_ID, item_index=0, input_sha256=item.served_sha256,
                reference_sha256=item.scoring_sha256, language="es",
            )  # fmt: skip
        ],
        dubbing={
            "rules": RULES.model_dump(mode="json"),
            "languages": ["es"],
            "measure_runtime": worker.measure_runtime,
            "original_max_failed_share": 0.0,
        },
    )


async def _run(tmp_path: Path, repos, files: Mapping[str, bytes], *, spoil=None) -> tuple[Orchestrator, Worker, Any]:
    """The contenders in ``files`` (hotkey: the file its entry returns) through a dubbing
    competition, up to their scored and persisted item. ``spoil`` is called with the
    worker once the item is sealed and before anything is scored."""
    worker = Worker(tmp_path)
    item = ingest(tmp_path / "item", worker.backends.dubbing, video=True).files
    if spoil is not None:
        spoil(worker)
    orch = _orchestrator(tmp_path, worker, repos, files)
    manifest = _manifest(worker, item)
    orch.create_competition(manifest, T0)
    orch.anchor_commitment(COMPETITION_ID, COMMITMENT_ROOT, T0)
    await orch.step(START)
    assert phase(orch, COMPETITION_ID) is Phase.ENROLLING
    for hotkey in files:
        enroll(orch, COMPETITION_ID, hotkey)
    orch.add_evaluation_item(
        COMPETITION_ID,
        input_path=item.served_path,
        reference_path=item.scoring_path,
        item_index=0,
        threshold_commitment="f" * 64,
        challenge_id="chal-dubbing-orch",
        now=FINALIZATION + M,
    )
    await orch.step(FINALIZATION)
    await orch.step(FINALIZATION + 2 * M)
    await orch.step(FINALIZATION + 3 * M)
    await orch.step(FINALIZATION + 10 * M)
    await orch.step(FINALIZATION + 15 * M)
    return orch, worker, item


def _bundles(orch: Orchestrator) -> list[dict[str, Any]]:
    return [json.loads(e["payload_json"])["bundle"] for e in events_of(orch, COMPETITION_ID, "audit_bundle_built")]


def _packet(orch: Orchestrator, bundle: dict[str, Any]) -> ItemScore:
    """The score packet a bundle names, read back from the audit store."""
    return ItemScore.model_validate_json(orch.store.get(ArtifactRef.model_validate(bundle["score_packet"])))


@pytest.mark.asyncio
async def test_the_orchestrator_scores_and_persists_a_dubbing_item(tmp_path, fixture_repos) -> None:
    voice = voice_file(tmp_path, bursts(LINES, rate=48000, only={0, 1, 3}))
    orch, worker, item = await _run(tmp_path, fixture_repos, {"hk-a": voice})
    assert not pers.is_halted(orch.conn, COMPETITION_ID), events_of(orch, COMPETITION_ID, pers.EVENT_HALTED)
    # one request, answered by the service with a packet
    assert worker.answers == [(200, "packet")]

    # the sandbox was given the served bundle, never the scoring one
    assert orch.runner.seen_inputs == [item.served_sha256]
    # the worker was asked with the manifest's values and the two bundles by digest
    [request] = worker.requests
    assert request.track == "dubbing"
    assert request.params == {"language": "es", "rules": rules_json(RULES),
                              "measure_runtime": worker.measure_runtime}  # fmt: skip
    assert (request.miner_input_digest, request.reference_digest) == (item.served_sha256, item.scoring_sha256)

    # the packet the orchestrator kept is the worker's, with every line in it
    [row] = orch.conn.execute("SELECT * FROM performance_history").fetchall()
    [bundle] = _bundles(orch)
    packet = _packet(orch, bundle)
    assert packet.track == "dubbing" and packet.gate_passed and packet.score == 1.0
    assert isinstance(packet.breakdown, DubbingBreakdown) and len(packet.breakdown.lines) == len(LINES)
    assert packet.breakdown.measure_runtime == worker.measure_runtime
    assert (row["valid"], row["item_score"], row["output_sha256"]) == (1, 1.0, packet.content_digest)
    assert row["score_packet_digest"] == bundle["score_packet"]["digest"]

    # the audit bundle binds the item: both bundles, the language, the commitment
    assert bundle["stage"] == LifecycleStage.COMPETITION_SEALED.value
    assert bundle["competition_item"] == {
        "item_index": 0,
        "input_sha256": item.served_sha256,
        "reference_sha256": item.scoring_sha256,
        "dubbing_language": "es",
        "item_commitment": _manifest(worker, item).evaluation_item_commitments[0],
    }
    assert bundle["challenge_input"]["digest"] == item.served_sha256
    assert bundle["reference_original"]["digest"] == item.scoring_sha256
    assert bundle["miner_output"]["digest"] == packet.content_digest
    assert bundle["scorer_version"] == worker.scorer_version
    assert row["audit_bundle_digest"] == hashlib.sha256(canonical_json_bytes(bundle)).hexdigest()
    assert phase(orch, COMPETITION_ID) is Phase.AWAITING_END_TIME


@pytest.mark.asyncio
async def test_a_track_the_tool_fails_on_costs_the_entry_and_not_the_competition(tmp_path, fixture_repos) -> None:
    # one entry whose track brings the measurement tool down: a refusal would be
    # retried and would then halt the competition for everybody
    samples = bursts(LINES, rate=48000, only={0, 1, 3})
    samples[0] = CRASH
    orch, worker, _item = await _run(tmp_path, fixture_repos, {"hk-a": voice_file(tmp_path, samples)})
    assert not pers.is_halted(orch.conn, COMPETITION_ID), events_of(orch, COMPETITION_ID, pers.EVENT_HALTED)
    assert worker.answers == [(200, "packet")]  # one answer, a packet, no retries
    [row] = orch.conn.execute("SELECT * FROM performance_history").fetchall()
    [bundle] = _bundles(orch)
    packet = _packet(orch, bundle)
    assert not packet.gate_passed and packet.score == 0.0
    assert [v.code for v in packet.violations] == ["VOICE_TRACK_UNMEASURABLE"]
    assert (row["valid"], row["item_score"]) == (0, 0.0)
    assert bundle["competition_item"]["dubbing_language"] == "es"
    assert phase(orch, COMPETITION_ID) is Phase.AWAITING_END_TIME


#: who returns what in the test below: one honest entry among files made to break a worker
HOSTILE = (
    "matroska-cut-at-100",  # the hundred bytes that once stopped a competition
    "mp4-with-a-huge-table",
    "flac-rate-switch",  # reaches the decoder, which fails on it twice
    "flac-zeroed-frames",
    "flac-flipped-bytes",
    "flac-unknown-length-junk",
    "wav-header-only",
    "garbage",
)
HOSTILE_HOTKEYS = ("hk-b", "hk-mal", "hk-sym", "hk-flood", "hk-exit", "hk-silent", "hk-lie", "hk-logflood")


@pytest.mark.asyncio
async def test_no_file_an_entry_returns_stops_the_competition_or_costs_another_entry(
    tmp_path, fixture_repos
) -> None:
    # Through the orchestrator's own branch: whatever the service answers that is not a
    # packet is retried and then halts the competition for everybody. So every file an
    # entry can return has to come back as a packet, with the failure the entry's own.
    made = hostile_files(tmp_path / "hostile")
    names = [name for name in HOSTILE if name in made]  # the FLAC-made ones need ffmpeg's encoder
    assert {"matroska-cut-at-100", "mp4-with-a-huge-table", "wav-header-only", "garbage"} <= set(names)
    files = {"hk-a": voice_file(tmp_path, bursts(LINES, rate=48000, only={0, 1, 3}))}
    whose = dict(zip(HOSTILE_HOTKEYS, names))
    files.update({hotkey: made[name][0].read_bytes() for hotkey, name in whose.items()})
    orch, worker, _item = await _run(tmp_path, fixture_repos, files)

    assert not pers.is_halted(orch.conn, COMPETITION_ID), events_of(orch, COMPETITION_ID, pers.EVENT_HALTED)
    assert phase(orch, COMPETITION_ID) is Phase.AWAITING_END_TIME
    # every request was answered once, with a packet: nothing was refused, nothing retried
    assert worker.answers == [(200, "packet")] * len(files)
    packets = {
        hashlib.sha256(files[hotkey]).hexdigest(): hotkey for hotkey in files
    }  # an entry's packet names the file it returned
    outcomes: dict[str, tuple[bool, float, list[str]]] = {}
    for bundle in _bundles(orch):
        packet = _packet(orch, bundle)
        outcomes[packets[packet.content_digest]] = (
            packet.gate_passed, packet.score, [v.code.value for v in packet.violations]
        )  # fmt: skip
    assert set(outcomes) == set(files)
    # the honest entry has its score, whatever the others returned
    assert outcomes["hk-a"] == (True, 1.0, [])
    for hotkey, name in whose.items():
        passed, score, codes = outcomes[hotkey]
        accepted = made[name][1]
        outcome = codes[0] if codes else "scored"
        assert outcome in accepted, (name, outcome)
        if outcome != "scored":
            assert (passed, score) == (False, 0.0), name
    if "flac-rate-switch" in names:
        # the real decoder was reached by an entry's bytes, failed on them, decoded the
        # item's own stem, failed on them again: the entry's failure, and still a packet
        assert any(
            outcomes[hotkey][2] == ["VOICE_TRACK_UNDECODABLE"]
            for hotkey, name in whose.items()
            if name.startswith("flac-")
        ), outcomes
    # the file that is no audio file at all is the entry's failure with the fixed reason
    assert outcomes[next(h for h, n in whose.items() if n == "matroska-cut-at-100")][2] == ["VOICE_TRACK_FORMAT"]
    rows = orch.conn.execute("SELECT valid, item_score FROM performance_history").fetchall()
    assert len(rows) == len(files)


@pytest.mark.asyncio
async def test_a_fault_of_the_validators_own_halts_and_is_nobodys_score(tmp_path, fixture_repos) -> None:
    # The other side of the same branch. Here the worker itself is at fault: its tool
    # reads the item's own original otherwise than the item was sealed with. The service
    # refuses (422), the orchestrator retries and then halts, and the honest entry is
    # NOT written down with a zero: a halt is loud and costs nobody a score.
    def spoil(worker: Worker) -> None:
        dubbing = worker.backends.dubbing
        worker.backends = replace(
            worker.backends,
            dubbing=DubbingScoring(measure=OtherReading(dubbing.measure), decoder=dubbing.decoder),
        )
        assert worker.backends.dubbing.runtime_commitment() == worker.measure_runtime

    voice = voice_file(tmp_path, bursts(LINES, rate=48000, only={0, 1, 3}))
    orch, worker, _item = await _run(tmp_path, fixture_repos, {"hk-a": voice}, spoil=spoil)
    assert worker.answers and set(worker.answers) == {(422, "dubbing_original_mismatch")}
    assert len(worker.answers) > 1  # retried before it was given up
    assert pers.is_halted(orch.conn, COMPETITION_ID)
    [halt] = events_of(orch, COMPETITION_ID, pers.EVENT_HALTED)
    assert f"failed after {len(worker.answers)} attempts" in json.loads(halt["payload_json"])["reason"]
    assert orch.conn.execute("SELECT COUNT(*) FROM performance_history").fetchone()[0] == 0
    assert _bundles(orch) == []


def test_the_orchestrator_creates_no_dubbing_competition_while_the_track_is_off(tmp_path, fixture_repos) -> None:
    worker = Worker(tmp_path)
    item = ingest(tmp_path / "item", worker.backends.dubbing).files
    orch = _orchestrator(tmp_path, worker, fixture_repos, {}, enabled=False)
    with pytest.raises(ManifestBoundsError, match="dubbing track is switched off"):
        orch.create_competition(_manifest(worker, item), T0)
    assert repo.get_competition(orch.conn, COMPETITION_ID) is None


# --- the listening round in the orchestrator ------------------------------------------------

LISTENING = {"finalists": 3, "aspects": ["timing", "voice"], "min_listeners": 3, "window_hours": 12.0}
CONTROL_TOKEN = "listening-control-token"


@pytest.mark.asyncio
async def test_the_orchestrator_runs_a_listening_round_and_publishes_it_with_the_result(
    tmp_path, fixture_repos
) -> None:
    from orchestrator_support import END

    from vidaio.chain.adapter import ChainNeuron, InMemoryChain
    from vidaio.competition.listening import Ballot, ListeningVotes, blind_labels, load_plan
    from vidaio.competition.listening_round import listening_deadline, plan_folder
    from vidaio.competition.manifest import DubbingListening
    from vidaio.competition.orchestrator.control import create_control_app

    pitches = {"hk-a": 200.0, "hk-b": 240.0, "hk-mal": 260.0}
    files = {hk: voice_file(tmp_path / hk, bursts(LINES, rate=48000, only={0, 1, 3}, hz=hz))
             for hk, hz in pitches.items()}  # fmt: skip
    worker = Worker(tmp_path)
    item = ingest(tmp_path / "item", worker.backends.dubbing, video=True).files
    orch = _orchestrator(tmp_path, worker, fixture_repos, files)
    manifest = _manifest(worker, item)
    manifest = manifest.model_copy(
        update={"dubbing": manifest.dubbing.model_copy(update={"listening": DubbingListening(**LISTENING)})}
    )
    manifest = manifest.__class__.model_validate(json.loads(manifest.canonical_json()))
    orch.create_competition(manifest, T0)
    orch.anchor_commitment(COMPETITION_ID, COMMITMENT_ROOT, T0)
    await orch.step(START)
    for hotkey in files:
        enroll(orch, COMPETITION_ID, hotkey)
    orch.add_evaluation_item(
        COMPETITION_ID, input_path=item.served_path, reference_path=item.scoring_path, item_index=0,
        threshold_commitment="f" * 64, challenge_id="chal-dubbing-orch", now=FINALIZATION + M,
    )  # fmt: skip
    for minutes in (0, 2, 3, 10, 15):
        await orch.step(FINALIZATION + minutes * M)
    assert phase(orch, COMPETITION_ID) is Phase.AWAITING_END_TIME
    deadline = listening_deadline(orch.conn, COMPETITION_ID, manifest)
    assert deadline is not None and deadline < END

    # the identities the finalists are chosen with come from the chain
    orch.chain = InMemoryChain(
        _neurons=[ChainNeuron(uid=40 + n, hotkey=hk, coldkey=f"ck-{hk}", ip=f"203.0.113.{40 + n}",
                              alpha_stake=10.0, emission=0.0) for n, hk in enumerate(files)],
        _block=5_000,
    )  # fmt: skip
    clock = {"now": FINALIZATION + 16 * M}
    orch._clock = lambda: clock["now"]
    app = create_control_app(orch, token=CONTROL_TOKEN)
    auth = {"Authorization": f"Bearer {CONTROL_TOKEN}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://control") as client:
        status = (await client.get(f"/competitions/{COMPETITION_ID}", headers=auth)).json()
        listening = {k: v for k, v in status["listening"].items() if k != "note"}
        assert listening == {"deadline": deadline.isoformat(), "listeners": None, "plan_sha256": None,
                             "finalists": None, "votes_sha256": None, "paid_order": None}  # fmt: skip
        assert "podium is the automatic order" in status["listening"]["note"]
        # nothing to plan before the listeners are named
        await orch.step(clock["now"])
        assert not events_of(orch, COMPETITION_ID, "listening_plan_built")
        too_few = await client.post(f"/competitions/{COMPETITION_ID}/listening/listeners", headers=auth,
                                    json={"operator": "op", "listeners": ["L1", "L2"]})  # fmt: skip
        assert too_few.status_code == 409 and "at least 3" in too_few.json()["detail"]["message"]
        named = await client.post(f"/competitions/{COMPETITION_ID}/listening/listeners", headers=auth,
                                  json={"operator": "op", "listeners": ["L3", "L1", "L2"]})  # fmt: skip
        assert named.status_code == 201 and named.json()["listeners"] == ["L1", "L2", "L3"]

        # the stage builds the plan
        await orch.step(clock["now"])
        [built] = [json.loads(e["payload_json"]) for e in events_of(orch, COMPETITION_ID, "listening_plan_built")]
        assert built["finalists"] == ["hk-a", "hk-b", "hk-mal"] and built["mixes"] == 3
        folder = plan_folder(orch.cfg.work_dir, COMPETITION_ID)
        plan = load_plan((folder / "plan.json").read_bytes())
        assert plan.census_block is None or plan.census_block == 5_000
        status = (await client.get(f"/competitions/{COMPETITION_ID}", headers=auth)).json()
        assert status["listening"]["plan_sha256"] == built["plan_sha256"]

        # the field is fixed from now on
        contender = next(c for c in repo.list_contenders(orch.conn, COMPETITION_ID) if c.hotkey == "hk-b")
        refused = await client.post(
            f"/competitions/{COMPETITION_ID}/contenders/{contender.contender_id}/reject", headers=auth,
            json={"operator": "op", "reason": "after the votes"},
        )  # fmt: skip
        assert refused.status_code == 409 and "field is fixed" in refused.json()["detail"]["message"]

        # the votes, through the control API, once
        secret = (folder / "label-secret").read_text().strip()
        order = ["hk-mal", "hk-a", "hk-b"]
        ballots = []
        for listener in plan.listeners:
            heard = plan.heard(0)
            assert set(blind_labels(secret, listener, 0, heard).values()) == set(heard)
            ballots.append(Ballot(listener=listener, item_index=0,
                                  scores={h: {a: 5 - order.index(h) for a in plan.aspects} for h in heard}))  # fmt: skip
        votes = ListeningVotes(competition_id=COMPETITION_ID, plan_sha256=plan.digest(), label_secret=secret,
                               aspects=plan.aspects, listeners=plan.listeners, ballots=ballots)  # fmt: skip
        body = {"operator": "op", "votes": votes.canonical_bytes().decode()}
        taken = await client.post(f"/competitions/{COMPETITION_ID}/listening/votes", headers=auth, json=body)
        assert taken.status_code == 201 and taken.json()["votes_sha256"] == votes.digest()
        again = await client.post(f"/competitions/{COMPETITION_ID}/listening/votes", headers=auth, json=body)
        assert again.status_code == 409
        # the status names the paid order among the finalists beside the automatic podium
        status = (await client.get(f"/competitions/{COMPETITION_ID}", headers=auth)).json()
        assert status["listening"]["paid_order"] == order

    # nothing of the competition is published before it is due
    await orch.step(deadline + M)
    assert phase(orch, COMPETITION_ID) is Phase.AWAITING_END_TIME
    assert not events_of(orch, COMPETITION_ID, pers.EVENT_COMPETITION_ARTIFACTS_PUBLISHED)
    # at the due time the round's files go out with the inputs and the outputs
    await orch.step(END)
    assert phase(orch, COMPETITION_ID) is Phase.COMPLETED
    published: dict[str, set[str]] = {}
    for event in events_of(orch, COMPETITION_ID, pers.EVENT_COMPETITION_ARTIFACTS_PUBLISHED):
        for kind, digests in json.loads(event["payload_json"]).items():
            published.setdefault(kind, set()).update(digests)
    assert {built["plan_sha256"], votes.digest()} | {m.record_sha256 for m in plan.mixes if m.heard} <= published["manifest"]
    assert {m.mix_sha256 for m in plan.mixes if m.heard} <= published["miner_output"]
    from vidaio.audit import ArtifactKind

    assert orch.store.get_digest_limited(
        ArtifactKind.MANIFEST, built["plan_sha256"], max_bytes=1 << 22
    ) == (folder / "plan.json").read_bytes()
