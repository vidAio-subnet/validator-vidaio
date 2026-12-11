"""A dubbing competition's listening round on the paid path, end to end and in process.

Four entries of three miners are scored by the scoring worker's real pipeline (the
stand-in measurement tool). Scoring closes; the operator names the listeners; the
orchestrator's stage builds the plan (the candidates with their identities at a chain
block, one finalist per coldkey, every finalist's mix of every item); the votes are
registered; the lifecycle completes the competition only once the round is over; the
round's files are published with the result; the epoch evidence binds the plan and the
votes and orders the result by the listeners' places; the finalizer publishes the log;
and an auditor derives the same result from the published files alone. A round that
places nobody leaves the order every other track has, exactly."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.integration.test_dubbing_competition import (
    CHALLENGE_ID,
    COMPETITION_ID,
    THRESHOLD_COMMITMENT,
    T0,
    auditor_for,
    dubbing_block,
    make_manifest,
    make_worker,
)
from tests.scoring_worker.dubbing_support import (
    LINES,
    WavOnlyDecoder,
    bursts,
    ingest,
    sha256_of,
    write_voice,
)
from vidaio.audit import (
    ArtifactKind,
    AuditConfig,
    CompetitionCommitment,
    CompetitionItemBinding,
    LifecycleStage,
    build_bundle,
    build_competition_commitment,
    canonical_json_bytes,
    make_store,
    reward_parameter_digest,
    sha256_hex,
)
from vidaio.auditor import Auditor, AuditorConfig, InMemoryBundleSource, ItemVerdictKind, SamplePolicy
from vidaio.authority import EpochFinalizer, build_audit_manifest
from vidaio.chain.adapter import ChainNeuron, InMemoryChain
from vidaio.competition import LifecycleEngine, migrate
from vidaio.competition import repository as repo
from vidaio.competition.config import CompetitionConfig
from vidaio.competition.economic_result import derive_competition_result
from vidaio.competition.epoch_evidence import build_competition_epoch_evidence
from vidaio.competition.item_commitment import dubbing_item_commitment
from vidaio.competition.interfaces import BatchItem, BatchOutput
from vidaio.competition.listening import Ballot, ListeningVotes, PlanDraw, blind_labels, draw_items, load_plan
from vidaio.competition.listening_round import completion_due, listening_deadline, plan_folder
from vidaio.competition.manifest import ManifestBoundsError, validate_against_config
from vidaio.competition.orchestrator import HttpScoringClient, listening_stage
from vidaio.competition.orchestrator import public_results
from vidaio.competition.orchestrator.persistence import record_submission_archived
from vidaio.competition.orchestrator.results import ResultNotReady, build_competition_result, result_payload
from vidaio.competition.states import Phase
from vidaio.core import connect
from vidaio.epoch import EpochLog, MinerCensusEntry
from vidaio.scoring import ItemScore
from vidaio.tokenomics.config import TokenomicsConfig
from vidaio.tokenomics.state import EmissionState, MinerSnapshot

LISTENING = {"finalists": 3, "aspects": ["timing", "voice"], "min_listeners": 3, "window_hours": 12.0}
LISTENERS = ["L1", "L2", "L3"]
#: hotkey -> (uid, coldkey, the pitch its voice is at). hk-a and hk-a2 are one miner.
ENTRIES = {
    "hk-a": (41, "ck-a", 200.0),
    "hk-a2": (45, "ck-a", 210.0),
    "hk-b": (42, "ck-b", 240.0),
    "hk-c": (43, "ck-c", 260.0),
}


@dataclass
class Game:
    tmp: Path
    worker: Any
    manifest: Any
    store: Any
    conn: Any
    chain: InMemoryChain
    tokenomics: TokenomicsConfig
    inputs: Path
    outputs: Path
    work: Path
    bundles: list[Any]
    scored_at: datetime
    engine: LifecycleEngine
    entries: dict[str, tuple[int, str, float]]

    @property
    def census(self) -> dict[str, MinerCensusEntry]:
        return {
            hotkey: MinerCensusEntry(uid=uid, hotkey=hotkey, coldkey=coldkey, ip=f"203.0.113.{uid}")
            for hotkey, (uid, coldkey, _hz) in self.entries.items()
        }


def scored_competition(
    tmp_path: Path,
    *,
    entries: dict[str, tuple[int, str, float]] = ENTRIES,
    listening: dict[str, Any] | None = LISTENING,
    languages: tuple[str, ...] = ("es",),
    **manifest_changes: Any,
) -> Game:
    """The entries scored on every item (one per language of ``languages``), every score
    persisted: AWAITING_END_TIME. ``listening``: the manifest's listening block
    (``None``: the manifest has none)."""
    tokenomics = TokenomicsConfig(competition_emissions_enabled=True)
    worker = make_worker(tmp_path)
    items = [
        # the first item is the one every test always had; the others say other words
        ingest(tmp_path / "item", worker.backends.dubbing, video=True).files
        if n == 0
        else ingest(tmp_path / f"item-{n}", worker.backends.dubbing, language=language, lines=[
            {**line, "text": f"{line['text']} {n}"} if "text" in line else line for line in LINES
        ]).files  # fmt: skip
        for n, language in enumerate(languages)
    ]
    commitments = [
        dubbing_item_commitment(competition_id=COMPETITION_ID, item_index=n, input_sha256=item.served_sha256,
                                reference_sha256=item.scoring_sha256, language=language)
        for n, (item, language) in enumerate(zip(items, languages, strict=True))
    ]  # fmt: skip
    manifest = make_manifest(
        worker, served=items[0].served_sha256, scoring=items[0].scoring_sha256,
        dubbing=dubbing_block(worker, languages=list(languages),
                              **({} if listening is None else {"listening": listening})),
        evaluation_item_commitments=commitments, **manifest_changes,
    )  # fmt: skip
    inputs, outputs = tmp_path / "pool-in", tmp_path / "pool-out"
    inputs.mkdir()
    outputs.mkdir()
    store = make_store(AuditConfig(backend="local", local_root=tmp_path / "audit", allow_plaintext_holdout=True))
    refs = []
    for item in items:
        shutil.copyfile(item.served_path, inputs / item.served_sha256)
        shutil.copyfile(item.scoring_path, inputs / item.scoring_sha256)
        refs.append((
            store.put(item.served_path.read_bytes(), ArtifactKind.CHALLENGE_INPUT),
            store.put(item.scoring_path.read_bytes(), ArtifactKind.REFERENCE_ORIGINAL),
        ))  # fmt: skip
    manifest_ref = store.put(manifest.canonical_json().encode("utf-8"), ArtifactKind.MANIFEST)

    conn = connect(":memory:")
    migrate(conn)
    repo.insert_competition(conn, manifest, T0)
    commitment = build_competition_commitment(
        CompetitionCommitment(
            manifest_digest=manifest.manifest_digest(), baseline_version=None,
            baseline_artifact_digest=None, baseline_provenance_digest=None,
            baseline_tree_digest=None, baseline_image_digest=None,
            dataset_selection_seed_commitment=manifest.scoring_seed_commitment,
            reward_param_digest=reward_parameter_digest(tokenomics),
        )
    )  # fmt: skip
    store.put(commitment.canonical_json, ArtifactKind.MANIFEST)
    anchor_at = T0 + timedelta(minutes=1)
    chain = InMemoryChain(
        _neurons=[
            ChainNeuron(uid=uid, hotkey=hotkey, coldkey=coldkey, ip=f"203.0.113.{uid}",
                        alpha_stake=10.0, emission=0.0)
            for hotkey, (uid, coldkey, _hz) in entries.items()
        ],
        _block=10_000, anchored=[commitment.payload], _anchor_blocks=[10],
        block_time_anchor=(10, anchor_at),
    )  # fmt: skip
    engine = LifecycleEngine(CompetitionConfig(dubbing_enabled=True))
    engine.mark_commitment_anchored(
        conn, COMPETITION_ID, commitment.root, anchor_at,
        onchain_evidence={
            "root": commitment.root, "anchor_netuid": 85, "payload_hex": commitment.payload.hex(),
            "payload_digest": sha256_hex(commitment.payload), "anchor_block": 10,
            "anchor_block_hash": chain.block_hash(10), "finalized_block": 10, "archive_verified": True,
        },
    )  # fmt: skip
    engine.tick(conn, manifest.start_time)
    item_ids = [
        repo.add_evaluation_item(
            conn, COMPETITION_ID, item_index=n,
            input_sha256=item.served_sha256, input_bytes=item.served_bytes,
            reference_sha256=item.scoring_sha256, reference_bytes=item.scoring_bytes,
            threshold_commitment=THRESHOLD_COMMITMENT, challenge_id=CHALLENGE_ID, now=T0,
        )  # fmt: skip
        for n, item in enumerate(items)
    ]
    client = HttpScoringClient(
        "http://scoring.test", conn, inputs_dir=inputs, outputs_dir=outputs,
        transport=worker.transport(), allow_noncanonical_runtime_for_report_or_tests=True,
    )  # fmt: skip
    bundles = []
    for n, (hotkey, (uid, _coldkey, hz)) in enumerate(entries.items()):
        contender_id = repo.enroll_contender(
            conn, COMPETITION_ID, hotkey=hotkey, repo_url=f"https://example.invalid/{hotkey}/entry",
            commit_sha=f"{uid:040x}", tree_sha=f"{uid + 7000:040x}", stake=10.0, now=T0,
        )  # fmt: skip
        repo.set_contender_image_digest(conn, contender_id, f"{uid:064x}", T0)
        repo.set_contender_status(conn, contender_id, "BUILT", T0)
        archive = store.put(f"source of {hotkey}".encode(), ArtifactKind.SUBMISSION_ARCHIVE)
        record_submission_archived(conn, COMPETITION_ID, contender_id, archive.digest, archive.byte_size, T0)
        voice = write_voice(tmp_path / f"voice-{n}.wav", bursts(LINES, rate=48000, only={0, 1, 3}, hz=hz))
        voice_sha = sha256_of(voice)
        shutil.copyfile(voice, outputs / voice_sha)
        output_ref = store.put(voice.read_bytes(), ArtifactKind.MINER_OUTPUT)
        for index, (item, item_id, (input_ref, reference_ref)) in enumerate(zip(items, item_ids, refs, strict=True)):
            packet_bytes = client.score_item(
                COMPETITION_ID, contender_id,
                BatchItem(item_id=item_id, item_index=index, input_sha256=item.served_sha256,
                          input_bytes=item.served_bytes),
                BatchOutput(item_id=item_id, output_sha256=voice_sha, output_bytes=voice.stat().st_size),
            ).packet_bytes  # fmt: skip
            packet = ItemScore.model_validate_json(packet_bytes)
            assert packet.gate_passed and packet.score == 1.0
            packet_ref = store.put(packet_bytes, ArtifactKind.SCORE_PACKET)
            bundle = build_bundle(
                challenge_id=CHALLENGE_ID, item_id=item.served_sha256, miner_hotkey=hotkey,
                commitment_hash=THRESHOLD_COMMITMENT, stage=LifecycleStage.COMPETITION_SEALED,
                challenge_input=input_ref, reference_original=reference_ref, miner_output=output_ref,
                manifest=manifest_ref, score_packet=packet_ref,
                competition_item=CompetitionItemBinding(
                    item_index=index, input_sha256=item.served_sha256, reference_sha256=item.scoring_sha256,
                    dubbing_language=languages[index], item_commitment=manifest.evaluation_item_commitments[index],
                ),
                execution_image_digest=f"{uid:064x}", scorer_version=worker.scorer_version,
                backend_versions=dict(packet.backend_versions), created_at=(T0 + timedelta(hours=5)).isoformat(),
            )  # fmt: skip
            bundle_ref = store.put(canonical_json_bytes(bundle.model_dump(mode="json")), ArtifactKind.AUDIT_BUNDLE)
            performance_id = repo.record_item_score(
                conn, COMPETITION_ID, contender_id=contender_id, item_id=item_id, packet_bytes=packet_bytes,
                output_bytes=output_ref.byte_size, now=T0 + timedelta(hours=5),
            )  # fmt: skip
            repo.set_audit_bundle_digest(conn, performance_id, bundle_ref.digest)
            bundles.append(bundle)
    for _input_ref, reference_ref in refs:
        store.release(reference_ref)
    scored_at = T0 + timedelta(hours=5, minutes=30)
    repo.set_status(conn, COMPETITION_ID, Phase.SCORING, scored_at)
    assert engine.mark_scores_persisted(conn, COMPETITION_ID, scored_at)
    return Game(
        tmp=tmp_path, worker=worker, manifest=manifest, store=store, conn=conn, chain=chain,
        tokenomics=tokenomics, inputs=inputs, outputs=outputs, work=tmp_path / "orchestrator",
        bundles=bundles, scored_at=scored_at, engine=engine, entries=dict(entries),
    )  # fmt: skip


def build_plan(game: Game, now: datetime) -> dict[str, Any] | None:
    return listening_stage.build_plan(
        game.conn, COMPETITION_ID, chain=game.chain, inputs_dir=game.inputs, outputs_dir=game.outputs,
        work_dir=game.work, decoder_factory=WavOnlyDecoder, now=now, store=game.store,
    )  # fmt: skip


def sheets(game: Game, order: list[str], *, complete: int = 3) -> bytes:
    """The votes file the operator's command writes: every listener puts the finalists
    in ``order`` (best first) on every item; listeners after the first ``complete``
    leave one cell empty. Labels are turned back into entries with the secret."""
    folder = plan_folder(game.work, COMPETITION_ID)
    plan = load_plan((folder / "plan.json").read_bytes())
    secret = (folder / "label-secret").read_text().strip()
    ballots = []
    for n, listener in enumerate(plan.listeners):
        for item in plan.items:
            heard = plan.heard(item.item_index)
            labels = blind_labels(secret, listener, item.item_index, heard)  # what the sheet shows
            scores = {hotkey: {a: 5 - order.index(hotkey) for a in plan.aspects} for hotkey in labels.values()}
            if n >= complete:
                scores[order[0]] = {plan.aspects[0]: 4}
            ballots.append(Ballot(listener=listener, item_index=item.item_index, scores=scores))
    votes = ListeningVotes(
        competition_id=COMPETITION_ID, plan_sha256=plan.digest(), label_secret=secret,
        aspects=plan.aspects, listeners=plan.listeners, ballots=ballots,
    )  # fmt: skip
    return votes.canonical_bytes()


def complete_and_publish(game: Game) -> datetime:
    """The lifecycle completes the competition when it is due; the orchestrator then
    publishes the round's files (as ``_publish_due_competition_artifacts`` does)."""
    due = completion_due(game.conn, repo.get_competition(game.conn, COMPETITION_ID))
    for kind, digest, size, path in listening_stage.public_files(game.conn, COMPETITION_ID, game.work):
        stored = game.store.put_file(path, kind)
        assert (stored.digest, stored.byte_size) == (digest, size)
    applied = game.engine.tick(game.conn, due)
    assert (COMPETITION_ID, Phase.AWAITING_END_TIME, Phase.COMPLETED) in applied
    return due


def finalize_and_audit(game: Game, completed_at: datetime) -> tuple[Any, EpochLog, Any]:
    evidence = build_competition_epoch_evidence(
        game.conn, competition_id=COMPETITION_ID, census_by_hotkey=game.census, store=game.store,
        tokenomics=game.tokenomics, through_time=completed_at,
    )  # fmt: skip
    assert evidence is not None
    snapshots = tuple(
        MinerSnapshot(uid=uid, hotkey=hotkey, coldkey=coldkey, ip=f"203.0.113.{uid}", track="compression",
                      accumulate_score=0.0, alpha_stake=10.0)
        for hotkey, (uid, coldkey, _hz) in game.entries.items()
    )  # fmt: skip
    log = EpochFinalizer(game.tokenomics, scorer_version=game.worker.scorer_version).build_log(
        epoch_id=1, close_block=359, snapshots=snapshots, burn_uid=94,
        audit_manifest=build_audit_manifest(evidence.scored_items, store=game.store,
                                            competition_input=evidence.competition_input),
        now=completed_at, competition_result=evidence.result,
        competition_packet_scores=evidence.packet_scores, competition_listening=evidence.listening,
    )  # fmt: skip
    reparsed = EpochLog.from_json(log.to_json())
    assert reparsed.log_digest() == log.log_digest()
    source = InMemoryBundleSource()
    for bundle in game.bundles:
        source.add(bundle)
    audit = Auditor(
        AuditorConfig(auditor_hotkey="auditor-listening", tokenomics=game.tokenomics, burn_uid=94),
        source, chain=game.chain,
    ).audit_epoch(reparsed, game.store, SamplePolicy(sample_rate=1.0), auditor_for(game.worker, game.tmp), completed_at)  # fmt: skip
    return evidence, reparsed, audit


def public_table(game: Game) -> list[dict[str, Any]]:
    """The public results table of the completed competition (as the public API makes it)."""
    plan = public_results.collect(game.conn, COMPETITION_ID)
    places = public_results.read_listening_places(game.store, plan)
    return public_results.assemble(plan, {}, places)["results"]


def diagnostic_result(game: Game, places: dict[str, int] | None) -> Any:
    from types import SimpleNamespace

    return build_competition_result(
        game.conn, COMPETITION_ID, applied_at=game.scored_at + timedelta(days=2),
        active_baseline=SimpleNamespace(version=0, artifact_digest="ab" * 32),
        uid_by_hotkey={hotkey: uid for hotkey, (uid, _ck, _hz) in game.entries.items()},
        listening_places=places,
    )  # fmt: skip


def economics(audit: Any) -> list[tuple[ItemVerdictKind, str, str]]:
    return [(v.verdict, v.code, v.detail) for v in audit.earning_verdicts if v.source == "competition-economics"]


# --- the whole way through ------------------------------------------------------------------


def test_the_listeners_decide_the_paid_order_and_an_auditor_derives_it_from_the_published_files(tmp_path):
    game = scored_competition(tmp_path)
    deadline = listening_deadline(game.conn, COMPETITION_ID, game.manifest)
    assert deadline == game.scored_at + timedelta(hours=12)

    # no plan before the listeners are named; the field is open until the plan exists
    assert build_plan(game, game.scored_at) is None
    assert listening_stage.reject_refusal(game.conn, COMPETITION_ID) is None
    with pytest.raises(listening_stage.ListeningStageError, match="needs at least 3"):
        listening_stage.register_listeners(game.conn, COMPETITION_ID, ["L1", "L2"], operator="op", now=game.scored_at)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)

    built = build_plan(game, game.scored_at + timedelta(hours=1))
    # one finalist per miner: hk-a2 is hk-a's miner and scored no better
    assert built["finalists"] == ["hk-a", "hk-b", "hk-c"] and built["listeners"] == LISTENERS
    assert built["mixes"] == 3
    folder = plan_folder(game.work, COMPETITION_ID)
    plan_bytes = (folder / "plan.json").read_bytes()
    assert hashlib.sha256(plan_bytes).hexdigest() == built["plan_sha256"]
    plan = load_plan(plan_bytes)
    assert [c.hotkey for c in plan.candidates] == ["hk-a", "hk-a2", "hk-b", "hk-c"]
    assert all(c.packet_digests and c.coldkey == ENTRIES[c.hotkey][1] for c in plan.candidates)
    assert oct((folder / "label-secret").stat().st_mode & 0o777) == "0o600"
    assert (folder / "label-secret").read_text().strip() not in plan_bytes.decode()
    # built once; and the field is fixed from now on
    assert build_plan(game, game.scored_at + timedelta(hours=2)) is None
    assert "field is fixed" in listening_stage.reject_refusal(game.conn, COMPETITION_ID)
    with pytest.raises(listening_stage.ListeningStageError, match="listeners are fixed"):
        listening_stage.register_listeners(game.conn, COMPETITION_ID, ["L4", "L5", "L6"], operator="op",
                                           now=game.scored_at)  # fmt: skip

    # the votes: once, before the deadline, only if they fit the plan
    votes = sheets(game, ["hk-c", "hk-b", "hk-a"])
    with pytest.raises(listening_stage.ListeningStageError, match="canonical form"):
        listening_stage.register_votes(game.conn, COMPETITION_ID, json.dumps(json.loads(votes), indent=1).encode(),
                                       operator="op", work_dir=game.work, now=game.scored_at + timedelta(hours=3))  # fmt: skip
    with pytest.raises(listening_stage.ListeningStageError, match="deadline has passed"):
        listening_stage.register_votes(game.conn, COMPETITION_ID, votes, operator="op", work_dir=game.work,
                                       now=deadline)  # fmt: skip
    registered = listening_stage.register_votes(
        game.conn, COMPETITION_ID, votes, operator="op", work_dir=game.work, now=game.scored_at + timedelta(hours=3)
    )
    assert registered["votes_sha256"] == hashlib.sha256(votes).hexdigest()
    with pytest.raises(listening_stage.ListeningStageError, match="registered once"):
        listening_stage.register_votes(game.conn, COMPETITION_ID, votes, operator="op", work_dir=game.work,
                                       now=game.scored_at + timedelta(hours=4))  # fmt: skip
    status = listening_stage.round_status(game.conn, COMPETITION_ID, game.manifest)
    assert status["votes_sha256"] == registered["votes_sha256"] and status["finalists"] == built["finalists"]

    # nothing completes, so nothing is published, before the competition is due
    assert game.engine.tick(game.conn, deadline - timedelta(minutes=1)) == []
    completed_at = complete_and_publish(game)
    assert completed_at >= deadline

    evidence, log, audit = finalize_and_audit(game, completed_at)
    bound = evidence.competition_input.listening
    assert (bound.outcome, bound.plan_digest, bound.votes_digest) == (
        "votes", built["plan_sha256"], registered["votes_sha256"]
    )  # fmt: skip
    # the listeners' order first; hk-a2 is deduplicated (hk-a's miner, a higher uid)
    assert [(c.hotkey, c.listening_place) for c in log.competition_result.contenders] == [
        ("hk-c", 1), ("hk-b", 2), ("hk-a", 3)
    ]  # fmt: skip
    assert log.reward_window_state.kind is EmissionState.CROWN
    assert log.reward_window_state.podium_hotkeys[0] == "hk-c"
    assert economics(audit) and all(v[0] is ItemVerdictKind.PASS for v in economics(audit)), economics(audit)

    # the public results table and the diagnostic result take the same places
    table = public_table(game)
    assert [(row["hotkey"], row.get("listening_place")) for row in table] == [
        ("hk-c", 1), ("hk-b", 2), ("hk-a", 3), ("hk-a2", None)
    ]  # fmt: skip
    # the database alone cannot order a competition with a round: the diagnostic
    # adapter refuses rather than give the score order
    with pytest.raises(ResultNotReady, match="listening round"):
        diagnostic_result(game, None)
    # and the preview payload carries the places the evidence gave
    payload = result_payload(log.competition_result)["contenders"]
    assert payload[0] == {"hotkey": "hk-c", "uid": 43, "score": 1.0, "listening_place": 1}


def test_a_round_that_places_nobody_pays_todays_order_exactly(tmp_path):
    game = scored_competition(tmp_path)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    build_plan(game, game.scored_at)
    # one listener left a cell empty: two counting listeners are too few
    listening_stage.register_votes(
        game.conn, COMPETITION_ID, sheets(game, ["hk-c", "hk-b", "hk-a"], complete=2), operator="op",
        work_dir=game.work, now=game.scored_at + timedelta(hours=1),
    )  # fmt: skip
    evidence, log, audit = finalize_and_audit(game, complete_and_publish(game))
    assert evidence.competition_input.listening.outcome == "too_few_listeners"
    # exactly the order (and the result) of the same competition without a round
    today = derive_competition_result(
        evidence.competition_input.model_copy(update={"listening": None}), evidence.packet_scores
    )
    assert log.competition_result == today
    assert all(c.listening_place is None for c in log.competition_result.contenders)
    assert [c.hotkey for c in today.contenders] == ["hk-a", "hk-b", "hk-c"]
    assert all(v[0] is ItemVerdictKind.PASS for v in economics(audit)), economics(audit)
    # the public table is the score order, with no listening key in any row
    table = public_table(game)
    assert [row["hotkey"] for row in table] == ["hk-a", "hk-a2", "hk-b", "hk-c"]
    assert not any("listening_place" in row for row in table)


def test_a_round_without_a_plan_by_its_deadline_places_nobody(tmp_path):
    game = scored_competition(tmp_path)
    # the listeners were never named: no plan, and after the deadline none is made
    deadline = listening_deadline(game.conn, COMPETITION_ID, game.manifest)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=deadline)
    assert build_plan(game, deadline) is None
    evidence, log, audit = finalize_and_audit(game, complete_and_publish(game))
    assert evidence.competition_input.listening.outcome == "no_plan"
    assert evidence.competition_input.listening.plan_digest is None
    assert all(c.listening_place is None for c in log.competition_result.contenders)
    assert all(v[0] is ItemVerdictKind.PASS for v in economics(audit)), economics(audit)


def test_an_auditor_that_cannot_read_the_round_does_not_pass_it(tmp_path):
    game = scored_competition(tmp_path)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    build_plan(game, game.scored_at)
    listening_stage.register_votes(game.conn, COMPETITION_ID, sheets(game, ["hk-b", "hk-c", "hk-a"]),
                                   operator="op", work_dir=game.work, now=game.scored_at)  # fmt: skip
    completed_at = complete_and_publish(game)
    evidence, log, _audit = finalize_and_audit(game, completed_at)
    # the published votes file goes missing: the auditor cannot derive the order
    digest = evidence.competition_input.listening.votes_digest
    root = game.tmp / "audit"
    for path in root.rglob(digest):
        os.remove(path)
    source = InMemoryBundleSource()
    for bundle in game.bundles:
        source.add(bundle)
    audit = Auditor(
        AuditorConfig(auditor_hotkey="auditor-listening", tokenomics=game.tokenomics, burn_uid=94),
        source, chain=game.chain,
    ).audit_epoch(log, game.store, SamplePolicy(sample_rate=1.0), auditor_for(game.worker, game.tmp), completed_at)  # fmt: skip
    verdicts = economics(audit)
    assert verdicts and all(v[0] is not ItemVerdictKind.PASS for v in verdicts), verdicts


def test_a_round_never_moves_completion_beyond_the_review_window(tmp_path):
    game = scored_competition(tmp_path)
    comp = repo.get_competition(game.conn, COMPETITION_ID)
    # window 12 h inside the 24 h review window: the due time is the review deadline
    assert completion_due(game.conn, comp) == comp.human_review_deadline
    # a manifest whose window is longer than the review window is refused at creation
    longer = game.manifest.model_copy(
        update={"dubbing": game.manifest.dubbing.model_copy(update={
            "listening": game.manifest.dubbing.listening.model_copy(update={"window_hours": 30.0})})}
    )  # fmt: skip
    with pytest.raises(ManifestBoundsError, match="longer than the human-review window"):
        validate_against_config(longer, CompetitionConfig(dubbing_enabled=True))
    validate_against_config(game.manifest, CompetitionConfig(dubbing_enabled=True))
    # and where one exists anyway (a config changed after creation), completion waits
    # for the round: nothing is published while votes are taken
    game.conn.execute(
        "UPDATE competitions SET manifest_json = ? WHERE competition_id = ?",
        (longer.canonical_json(), COMPETITION_ID),
    )
    due = completion_due(game.conn, comp)
    assert due == game.scored_at + timedelta(hours=30) > comp.human_review_deadline
    assert game.engine.tick(game.conn, comp.human_review_deadline + timedelta(hours=1)) == []


# --- a round that draws its items ----------------------------------------------------------

THREE = {"hk-a": (41, "ck-a", 200.0), "hk-b": (42, "ck-b", 240.0), "hk-c": (43, "ck-c", 260.0)}
#: two items per language: three clips into Spanish (two are drawn), one into French
#: (heard whole)
DRAWN = {**LISTENING, "items_per_language": 2}
DRAW_LANGUAGES = ("es", "es", "es", "fr")
#: the draw's instant is end_time less window_hours: T0 + 8 h, after the entries closed
#: (T0 + 3 h) and after scoring closed (T0 + 5 h 30)
DRAW_END = T0 + timedelta(hours=20)


def drawn_competition(tmp_path: Path) -> Game:
    return scored_competition(tmp_path, entries=THREE, listening=DRAWN, languages=DRAW_LANGUAGES, end_time=DRAW_END)


def draw_of(game: Game) -> tuple[datetime, int, list[tuple[int, str, str]]]:
    """(the draw's instant, its block as anyone finds it on the chain, every item)."""
    at = DRAW_END - timedelta(hours=LISTENING["window_hours"])
    block = next(n for n in range(game.chain.finalized_block() + 1) if game.chain.block_time(n) >= at)
    every = [(n, commitment, language) for n, (commitment, language)
             in enumerate(zip(game.manifest.evaluation_item_commitments, DRAW_LANGUAGES, strict=True))]  # fmt: skip
    return at, block, every


def test_a_round_that_draws_hears_its_draw_from_a_block_nobody_chooses(tmp_path):
    game = drawn_competition(tmp_path)
    at, block, every = draw_of(game)
    assert at == T0 + timedelta(hours=8) and game.scored_at < at
    # the listeners get window_hours from the draw's instant, so until end_time; the
    # completion is where it always was (the human-review deadline here)
    deadline = listening_deadline(game.conn, COMPETITION_ID, game.manifest)
    assert deadline == DRAW_END > game.scored_at + timedelta(hours=12)
    comp = repo.get_competition(game.conn, COMPETITION_ID)
    assert completion_due(game.conn, comp) == comp.human_review_deadline
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)

    # while no finalized block has reached the instant there is no plan, and nothing is
    # fixed: the field and the listeners stay open
    head = game.chain.finalized_block()
    game.chain._block = block - 1
    assert listening_stage.read_draw_block(game.chain, at) is None
    assert build_plan(game, game.scored_at + timedelta(hours=1)) is None
    assert listening_stage.reject_refusal(game.conn, COMPETITION_ID) is None
    game.chain._block = block
    assert listening_stage.read_draw_block(game.chain, at) == (block, game.chain.block_hash(block))
    # a later reading finds the same block, whenever it is made
    game.chain._block = head
    assert listening_stage.read_draw_block(game.chain, at) == (block, game.chain.block_hash(block))

    built = build_plan(game, at + timedelta(minutes=5))
    plan = load_plan((plan_folder(game.work, COMPETITION_ID) / "plan.json").read_bytes())
    seed = game.chain.block_hash(block)
    assert plan.draw == PlanDraw(items_per_language=2, at=at, block=block, block_hash=seed)
    heard = draw_items(seed, every, 2)
    assert [(i.item_index, i.item_commitment, i.language) for i in plan.items] == list(heard)
    # two of the three Spanish clips, and the one French clip
    assert [language for _n, _c, language in heard] == ["es", "es", "fr"]
    assert built["draw_block"] == block and built["items"] == [n for n, _c, _l in heard]
    # scoring closed before the instant: the draw was unknown until the scores were fixed
    assert (built["scoring_closed_at"], built["scoring_closed_after_draw"]) == (game.scored_at.isoformat(), False)
    assert built["mixes"] == 3 * 3 and {mix.item_index for mix in plan.mixes} == set(built["items"])
    folder = plan_folder(game.work, COMPETITION_ID)
    assert sorted(p.name for p in (folder / "mixes" / "hk-a").glob("*.wav")) == [
        f"item-{n:03d}.wav" for n in built["items"]
    ]

    # votes after window_hours from the close of scoring, before end_time, are taken
    votes = sheets(game, ["hk-c", "hk-b", "hk-a"])
    listening_stage.register_votes(game.conn, COMPETITION_ID, votes, operator="op", work_dir=game.work,
                                   now=T0 + timedelta(hours=19))  # fmt: skip
    completed_at = complete_and_publish(game)
    evidence, log, audit = finalize_and_audit(game, completed_at)
    assert evidence.competition_input.listening.outcome == "votes"
    assert evidence.competition_input.listening.items_per_language == 2
    assert [(c.hotkey, c.listening_place) for c in log.competition_result.contenders] == [
        ("hk-c", 1), ("hk-b", 2), ("hk-a", 3)
    ]  # fmt: skip
    # the auditor held the plan's items to its draw and its block to the chain
    assert economics(audit) and all(v[0] is ItemVerdictKind.PASS for v in economics(audit)), economics(audit)
    # an auditor whose chain cannot show the draw's block has not verified the round:
    # a skip, never a pass or a failure
    hidden = HiddenBlock(game.chain, block)
    source = InMemoryBundleSource()
    for bundle in game.bundles:
        source.add(bundle)
    blind = Auditor(
        AuditorConfig(auditor_hotkey="auditor-listening", tokenomics=game.tokenomics, burn_uid=94),
        source, chain=hidden,
    ).audit_epoch(log, game.store, SamplePolicy(sample_rate=1.0), auditor_for(game.worker, game.tmp), completed_at)  # fmt: skip
    verdicts = economics(blind)
    assert verdicts and all(
        v[0] is ItemVerdictKind.SKIP and v[1] == "COMPETITION_UNVERIFIED" and f"block {block} has no readable hash" in v[2]
        for v in verdicts
    ), verdicts  # fmt: skip


class HiddenBlock:
    """A chain that cannot show one block's hash (a pruned or failing endpoint)."""

    def __init__(self, chain: InMemoryChain, hidden: int) -> None:
        self.chain, self.hidden = chain, hidden

    def __getattr__(self, name: str) -> Any:
        return getattr(self.chain, name)

    def block_hash(self, number: int) -> str | None:
        return None if number == self.hidden else self.chain.block_hash(number)


def test_a_drawn_plan_is_held_to_its_draw_and_its_block_to_the_chain(tmp_path):
    from vidaio.competition.listening import PlanItem
    from vidaio.competition.listening_evidence import (
        DrawMismatch,
        DrawUnavailable,
        manifest_binding_problems,
        verify_draw_on_chain,
    )

    game = drawn_competition(tmp_path)
    at, block, every = draw_of(game)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    # the plan's maker takes a later block, whose draw it likes better: every item it
    # lists is that block's draw, so only the chain can tell
    honest = draw_items(game.chain.block_hash(block), every, 2)
    later = next(n for n in range(block + 1, block + 500) if draw_items(game.chain.block_hash(n), every, 2) != honest)
    job = listening_stage.prepare_plan(
        game.conn, COMPETITION_ID, identities={n.hotkey: (n.uid, n.coldkey) for n in game.chain.neurons()},
        census_block=game.chain.finalized_block(), inputs_dir=game.inputs, outputs_dir=game.outputs,
        work_dir=game.work, now=at + timedelta(minutes=5), store=game.store,
        draw_block=(later, game.chain.block_hash(later)),
    )  # fmt: skip
    listening_stage.record_plan(game.conn, COMPETITION_ID, listening_stage.render_plan(job, WavOnlyDecoder()),
                                at + timedelta(minutes=5))  # fmt: skip
    listening_stage.register_votes(game.conn, COMPETITION_ID, sheets(game, ["hk-c", "hk-b", "hk-a"]),
                                   operator="op", work_dir=game.work, now=at + timedelta(hours=1))  # fmt: skip
    evidence, log, audit = finalize_and_audit(game, complete_and_publish(game))
    verdicts = economics(audit)
    assert verdicts and any(
        v[0] is ItemVerdictKind.FAIL and f"block {later} is not the first at or after" in v[2] for v in verdicts
    ), verdicts  # fmt: skip
    forged = load_plan(evidence.listening.plan)
    with pytest.raises(DrawMismatch, match="is not the first at or after"):
        verify_draw_on_chain(game.chain, forged, game.manifest)
    # the authority's own check before it publishes refuses it too
    from vidaio.audit import make_public_store
    from vidaio.authority import EpochIndex, ScoringAuthority
    from vidaio.epoch import EpochLogInvalid

    authority = ScoringAuthority(
        {"core": {"metrics_port": 0}, "authority": {"http_host": "127.0.0.1", "http_port": 0, "metrics_port": 0,
                                                    "netuid": 85, "burn_uid": 94, "scorer_version": "scorer-v1"}},
        metrics_port=0, store=game.store, chain=game.chain, index=EpochIndex.open(tmp_path / "authority.db"),
        public_store=make_public_store(AuditConfig(backend="local", local_root=tmp_path / "audit",
                                                   allow_plaintext_holdout=True)),
        finalizer=EpochFinalizer(game.tokenomics, scorer_version="scorer-v1"),
    )  # fmt: skip
    audit_manifest = build_audit_manifest(evidence.scored_items, store=game.store,
                                          competition_input=evidence.competition_input)  # fmt: skip
    try:
        authority._verify_competition_anchor(audit_manifest, epoch_close_block=359)  # the anchor itself holds
        with pytest.raises(EpochLogInvalid, match=f"block {later} is not the first at or after"):
            authority._verify_competition_anchor(audit_manifest, epoch_close_block=359, listening=evidence.listening)
    finally:
        authority.close()

    # the honest block passes; anything else about it is caught
    plan = forged.model_copy(update={
        "draw": forged.draw.model_copy(update={"block": block, "block_hash": game.chain.block_hash(block)}),
        "items": tuple(PlanItem(item_index=n, item_commitment=c, language=lang) for n, c, lang in honest),
    })  # fmt: skip
    verify_draw_on_chain(game.chain, plan, game.manifest)

    def with_draw(**changes: Any) -> Any:
        return plan.model_copy(update={"draw": plan.draw.model_copy(update=changes)})

    with pytest.raises(DrawMismatch, match="comes before the draw's instant"):
        verify_draw_on_chain(game.chain, with_draw(block=block - 1, block_hash=game.chain.block_hash(block - 1)),
                             game.manifest)  # fmt: skip
    with pytest.raises(DrawMismatch, match="is not the listening plan's seed"):
        verify_draw_on_chain(game.chain, with_draw(block_hash="0" * 64), game.manifest)
    with pytest.raises(DrawMismatch, match="manifest's instant"):
        verify_draw_on_chain(game.chain, with_draw(at=at + timedelta(seconds=1)), game.manifest)
    head = game.chain.finalized_block()
    game.chain._block = block - 1
    with pytest.raises(DrawUnavailable, match="not finalized"):
        verify_draw_on_chain(game.chain, plan, game.manifest)
    game.chain._block = head
    with pytest.raises(DrawUnavailable, match="block_time"):
        verify_draw_on_chain(LyingChain(game.chain, set()), plan, game.manifest)
    with pytest.raises(DrawMismatch, match="manifest does not"):
        verify_draw_on_chain(game.chain, plan, make_manifest_without_draw(game))
    with pytest.raises(DrawMismatch, match="draws 3 items per language, the anchored manifest 2"):
        verify_draw_on_chain(game.chain, with_draw(items_per_language=3), game.manifest)
    # the input's draw is the manifest's
    assert manifest_binding_problems(game.manifest, evidence.competition_input.model_copy(update={
        "listening": evidence.competition_input.listening.model_copy(update={"items_per_language": None})}),
        plan) == ["the listening round's draw is not the anchored manifest's (None items per language against 2)"]

    # a plan whose items are not the draw its block gives is refused by the evidence and
    # the auditor alike (manifest_binding_problems), whatever its block
    (left_out,) = [item for item in every if item not in honest and item[2] == "es"]
    swapped = sorted([*honest[1:], left_out])  # the first Spanish clip drawn, swapped for the other
    other_items = plan.model_copy(update={"items": tuple(
        PlanItem(item_index=n, item_commitment=c, language=lang) for n, c, lang in swapped)})  # fmt: skip
    assert "the listening plan's items are not the competition's items its draw's block gives" in (
        manifest_binding_problems(game.manifest, evidence.competition_input, other_items)
    )
    assert manifest_binding_problems(game.manifest, evidence.competition_input, plan) == []
    # and a drawn round's plan that hears every item is no plan of it
    whole = plan.model_copy(update={"draw": None, "items": tuple(
        PlanItem(item_index=n, item_commitment=c, language=lang) for n, c, lang in every)})  # fmt: skip
    assert manifest_binding_problems(game.manifest, evidence.competition_input, whole) == [
        "the manifest draws 2 items per language and the plan does not"
    ]


class StageHost:
    """What ``Orchestrator._stage_awaiting`` reads of its orchestrator, over a game; the
    chain counts its reads."""

    def __init__(self, game: Game, now: datetime) -> None:
        from prometheus_client import CollectorRegistry, Counter

        self.game, self.reads = game, 0
        self.conn, self.store = game.conn, game.store
        self.inputs_dir, self.outputs_dir = game.inputs, game.outputs
        self.cfg = SimpleNamespace(listening_ffmpeg_path="ffmpeg", listening_decode_timeout_seconds=30,
                                   work_dir=game.work)  # fmt: skip
        self.scoring_client = None
        self.log = logging.getLogger("vidaio.test.listening_stage")
        self.registry = CollectorRegistry()
        self.m_listening_plans = Counter("vidaio_orchestrator_listening_plans_total", "plans", ["draw"],
                                         registry=self.registry)  # fmt: skip
        self.clock = now
        host = self

        class CountingChain:
            def __getattr__(self, name: str) -> Any:
                host.reads += 1
                return getattr(game.chain, name)

        self.chain = CountingChain()

    def now(self) -> datetime:
        return self.clock

    def tick(self, now: datetime) -> None:
        import asyncio

        from vidaio.competition.orchestrator.service import Orchestrator

        self.clock = now
        asyncio.run(Orchestrator._stage_awaiting(self, COMPETITION_ID, now))

    def plans(self, draw: str) -> float:
        return self.registry.get_sample_value("vidaio_orchestrator_listening_plans_total", {"draw": draw}) or 0.0

    def events(self, kind: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT payload_json FROM events WHERE competition_id = ? AND event_type = ? ORDER BY event_id",
            (COMPETITION_ID, kind),
        ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]


@pytest.fixture()
def stage_mixes(monkeypatch):
    """The stage's decoder is the tests' WAV reader, and its runtime check passes."""
    import vidaio.scoring_worker.dubbing_pipeline as pipeline

    monkeypatch.setattr(pipeline, "FfmpegAudioDecoder", lambda *_a, **_k: WavOnlyDecoder())
    monkeypatch.setattr(listening_stage, "require_committed_decoder", lambda *_a, **_k: None)


def test_the_orchestrators_stage_waits_for_the_draw_block_and_builds_its_draw_once(tmp_path, stage_mixes):
    game = drawn_competition(tmp_path)
    at, block, every = draw_of(game)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    host = StageHost(game, at)
    # before the instant the chain is not even read
    host.tick(at - timedelta(minutes=1))
    assert host.reads == 0 and not host.events("listening_plan_started")
    # at the instant, while the draw block is not finalized: nothing is fixed, rejects open
    head = game.chain.finalized_block()
    game.chain._block = block - 1
    host.tick(at)
    assert host.reads > 0 and not host.events("listening_plan_started")
    assert listening_stage.reject_refusal(game.conn, COMPETITION_ID) is None
    assert not plan_folder(game.work, COMPETITION_ID).exists()
    # once it is: the plan of that block's draw, recorded once
    game.chain._block = head
    host.tick(at + timedelta(minutes=5))
    plan = load_plan((plan_folder(game.work, COMPETITION_ID) / "plan.json").read_bytes())
    seed = game.chain.block_hash(block)
    assert (plan.draw.block, plan.draw.block_hash) == (block, seed)
    assert [(i.item_index, i.item_commitment, i.language) for i in plan.items] == list(draw_items(seed, every, 2))
    [built] = host.events("listening_plan_built")
    assert built["draw_block"] == block and built["scoring_closed_after_draw"] is False
    assert host.plans("drawn") == 1 and host.plans("scoring_closed_after_draw") == 0
    host.tick(at + timedelta(minutes=10))
    assert len(host.events("listening_plan_built")) == 1 and host.plans("drawn") == 1


def test_a_scoring_that_closes_after_the_draws_instant_is_recorded_and_said_once(tmp_path, stage_mixes, caplog,
                                                                              monkeypatch):  # fmt: skip
    # end_time T0 + 16 h: the instant (T0 + 4 h) is after finalization (T0 + 3 h) and
    # before scoring closed (T0 + 5 h 30); creation would refuse it under the default
    # competition.listening_draw_min_scoring_hours, the manifest model alone does not
    game = scored_competition(tmp_path, entries=THREE, listening=DRAWN, languages=DRAW_LANGUAGES,
                              end_time=T0 + timedelta(hours=16))  # fmt: skip
    at = T0 + timedelta(hours=4)
    with pytest.raises(ManifestBoundsError, match="listening_draw_min_scoring_hours"):
        validate_against_config(game.manifest, CompetitionConfig(dubbing_enabled=True))
    # the votes are taken window_hours from the close of scoring, the later of the two
    assert listening_deadline(game.conn, COMPETITION_ID, game.manifest) == game.scored_at + timedelta(hours=12)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    host = StageHost(game, game.scored_at)
    real_render, failures = listening_stage.render_plan, []

    def render_once_failing(job: Any, decoder: Any) -> dict[str, Any]:
        if not failures:
            failures.append(job)
            raise OSError("the disk filled up while the mixes were rendered")
        return real_render(job, decoder)

    monkeypatch.setattr(listening_stage, "render_plan", render_once_failing)
    late = "scoring closed after the listening draw's instant"
    with caplog.at_level(logging.WARNING, logger="vidaio.test.listening_stage"):
        host.tick(game.scored_at + timedelta(minutes=5))  # the render fails: retried, nothing said
        assert not host.events("listening_plan_built") and failures
        assert not [r for r in caplog.records if late in r.getMessage()]
        host.tick(game.scored_at + timedelta(minutes=10))  # built from the fixed block all the same
        host.tick(game.scored_at + timedelta(minutes=15))
    assert len([r for r in caplog.records if late in r.getMessage()]) == 1
    [built] = host.events("listening_plan_built")
    assert built["scoring_closed_after_draw"] is True and built["scoring_closed_at"] == game.scored_at.isoformat()
    assert built["draw_block"] == next(
        n for n in range(game.chain.finalized_block() + 1) if game.chain.block_time(n) >= at
    )  # fmt: skip
    assert host.plans("scoring_closed_after_draw") == 1 and host.plans("drawn") == 0
    status = listening_stage.round_status(game.conn, COMPETITION_ID, game.manifest)
    assert status["draw"] == {"at": at.isoformat(), "items_per_language": 2, "block": built["draw_block"],
                              "scoring_closed_after_draw": True}  # fmt: skip


def make_manifest_without_draw(game: Game) -> Any:
    listening = game.manifest.dubbing.listening.model_copy(update={"items_per_language": None})
    dubbing = game.manifest.dubbing.model_copy(update={"listening": listening})
    return game.manifest.model_copy(update={"dubbing": dubbing})


# --- what the third review found an authority could do, and can no longer -----------------

FOUR = {"hk-a": (41, "ck-a", 200.0), "hk-b": (42, "ck-b", 240.0), "hk-c": (43, "ck-c", 260.0),
        "hk-d": (44, "ck-d", 280.0)}  # fmt: skip


class LyingChain:
    """The orchestrator's view of the chain when the plan is made, with some entries left
    out (as a plan's maker who wants them out of the finalists would read it)."""

    def __init__(self, honest: InMemoryChain, omit: set[str]) -> None:
        self.honest, self.omit = honest, omit

    def finalized_block(self) -> int:
        return self.honest.finalized_block()

    def neurons_at(self, block: int) -> list[ChainNeuron]:
        return [n for n in self.honest.neurons() if n.hotkey not in self.omit]


def audit_of(game: Game, log: EpochLog, completed_at: datetime) -> Any:
    source = InMemoryBundleSource()
    for bundle in game.bundles:
        source.add(bundle)
    return Auditor(
        AuditorConfig(auditor_hotkey="auditor-listening", tokenomics=game.tokenomics, burn_uid=94),
        source, chain=game.chain,
    ).audit_epoch(log, game.store, SamplePolicy(sample_rate=1.0), auditor_for(game.worker, game.tmp), completed_at)  # fmt: skip


def test_a_round_the_manifest_does_not_have_is_refused_by_the_auditor_and_the_guard(tmp_path):
    from vidaio.competition.economic_result import ListeningEvidence
    from vidaio.competition.epoch_evidence import CompetitionEvidenceError
    from vidaio.competition.evidence_guard import precheck_applicable
    from vidaio.competition.listening import (
        ListeningPlan,
        PlanItem,
        PlanMix,
        automatic_order,
        label_commitment,
        podium,
        select_finalists,
    )
    from vidaio.epoch.log import CompetitionListeningInput

    # a competition anchored WITHOUT a listening round completes as any automatic one
    game = scored_competition(tmp_path, entries=FOUR, listening=None)
    comp = repo.get_competition(game.conn, COMPETITION_ID)
    due = completion_due(game.conn, comp)
    game.engine.tick(game.conn, due)
    evidence = build_competition_epoch_evidence(
        game.conn, competition_id=COMPETITION_ID, census_by_hotkey=game.census, store=game.store,
        tokenomics=game.tokenomics, through_time=due,
    )  # fmt: skip
    assert evidence.competition_input.listening is None
    # the authority attaches a round it made up afterwards, reversing the order
    candidates = automatic_order(listening_stage.listening_candidates(
        game.conn, COMPETITION_ID, game.manifest,
        {h: (u, ck) for h, (u, ck, _hz) in FOUR.items()}, game.store))  # fmt: skip
    finalists = select_finalists(candidates, count=4, podium_min_score=0.3)
    secret = "6" * 64
    plan = ListeningPlan(
        competition_id=COMPETITION_ID, manifest_sha256=game.manifest.manifest_digest(), aspects=("voice",),
        finalists=finalists, candidates=candidates, census_block=1,
        items=[PlanItem(item_index=0, item_commitment=game.manifest.evaluation_item_commitments[0], language="es")],
        mixes=[PlanMix(hotkey=f.hotkey, item_index=0, mix_sha256="1" * 64, record_sha256="2" * 64) for f in finalists],
        listeners=("L1", "L2", "L3"), label_commitment=label_commitment(secret),
    )  # fmt: skip
    order = ["hk-d", "hk-c", "hk-b", "hk-a"]
    votes = ListeningVotes(
        competition_id=COMPETITION_ID, plan_sha256=plan.digest(), label_secret=secret, aspects=("voice",),
        listeners=("L1", "L2", "L3"),
        ballots=[Ballot(listener=n, item_index=0, scores={h: {"voice": 5 - order.index(h)} for h in order})
                 for n in ("L1", "L2", "L3")],
    )  # fmt: skip
    plan_bytes, votes_bytes = plan.canonical_bytes(), votes.canonical_bytes()
    game.store.put(plan_bytes, ArtifactKind.MANIFEST)
    game.store.put(votes_bytes, ArtifactKind.MANIFEST)
    forged = evidence.competition_input.model_copy(update={"listening": CompetitionListeningInput(
        finalists=4, min_listeners=3, plan_digest=hashlib.sha256(plan_bytes).hexdigest(),
        plan_bytes=len(plan_bytes), votes_digest=hashlib.sha256(votes_bytes).hexdigest(),
        votes_bytes=len(votes_bytes), outcome=podium(plan, votes, min_listeners=3).outcome)})  # fmt: skip
    round_files = ListeningEvidence(plan=plan_bytes, votes=votes_bytes)
    forged_result = derive_competition_result(forged, evidence.packet_scores, round_files)
    assert [c.hotkey for c in forged_result.contenders] == order  # what the forgery would pay
    # the evidence guard holds the input to the manifest it was built from
    from dataclasses import replace as dc_replace

    with pytest.raises(CompetitionEvidenceError, match="anchored manifest does not"):
        precheck_applicable(game.tokenomics, None, dc_replace(
            evidence, competition_input=forged, result=forged_result, listening=round_files), now=due)  # fmt: skip
    # and the auditor fails the published result
    snapshots = tuple(
        MinerSnapshot(uid=u, hotkey=h, coldkey=ck, ip=f"203.0.113.{u}", track="compression",
                      accumulate_score=0.0, alpha_stake=10.0)
        for h, (u, ck, _hz) in FOUR.items()
    )  # fmt: skip
    log = EpochFinalizer(game.tokenomics, scorer_version=game.worker.scorer_version).build_log(
        epoch_id=1, close_block=359, snapshots=snapshots, burn_uid=94,
        audit_manifest=build_audit_manifest(evidence.scored_items, store=game.store, competition_input=forged),
        now=due, competition_result=forged_result, competition_packet_scores=evidence.packet_scores,
        competition_listening=round_files,
    )  # fmt: skip
    verdicts = economics(audit_of(game, EpochLog.from_json(log.to_json()), due))
    assert verdicts and any(v[0] is ItemVerdictKind.FAIL and "anchored manifest does not" in v[2]
                            for v in verdicts), verdicts  # fmt: skip


def test_an_entry_left_out_of_the_plans_chain_read_voids_the_round(tmp_path):
    # the plan's maker leaves the automatic number one out of its chain read: it is
    # listed as unregistered and cannot be a finalist. It is registered at the close, so
    # the round is void and the automatic order, with it first, is paid
    game = scored_competition(tmp_path, entries=FOUR)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    built = listening_stage.build_plan(
        game.conn, COMPETITION_ID, chain=LyingChain(game.chain, {"hk-a"}), inputs_dir=game.inputs,
        outputs_dir=game.outputs, work_dir=game.work, decoder_factory=WavOnlyDecoder,
        now=game.scored_at + timedelta(minutes=5), store=game.store,
    )  # fmt: skip
    assert built["finalists"] == ["hk-b", "hk-c", "hk-d"]
    listening_stage.register_votes(game.conn, COMPETITION_ID, sheets(game, ["hk-b", "hk-c", "hk-d"]),
                                   operator="op", work_dir=game.work, now=game.scored_at + timedelta(hours=1))  # fmt: skip
    evidence, log, audit = finalize_and_audit(game, complete_and_publish(game))
    assert evidence.competition_input.listening.outcome == "identities_unproven"
    assert [c.hotkey for c in log.competition_result.contenders] == ["hk-a", "hk-b", "hk-c", "hk-d"]
    assert all(c.listening_place is None for c in log.competition_result.contenders)
    assert log.reward_window_state.podium_hotkeys[0] == "hk-a"
    assert all(v[0] is ItemVerdictKind.PASS for v in economics(audit)), economics(audit)


def test_a_candidate_whose_packets_are_not_this_competitions_is_refused(tmp_path):
    import dataclasses

    from vidaio.competition.epoch_evidence import CompetitionEvidenceError
    from vidaio.competition.listening import Finalist, automatic_order, select_finalists

    game = scored_competition(tmp_path, entries=FOUR)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    job = listening_stage.prepare_plan(
        game.conn, COMPETITION_ID, identities={n.hotkey: (n.uid, n.coldkey) for n in game.chain.neurons()},
        census_block=game.chain.finalized_block(), inputs_dir=game.inputs, outputs_dir=game.outputs,
        work_dir=game.work, now=game.scored_at + timedelta(minutes=5), store=game.store,
    )  # fmt: skip
    # a phantom that never entered: a real entry's packets rewritten to its hotkey and to
    # another competition's challenge, and the real entry's bundles named beside them
    real = job.candidates[0]
    phantom_packets = []
    for digest in real.packet_digests:
        packet = json.loads(game.store.get_digest_limited(ArtifactKind.SCORE_PACKET, digest, max_bytes=1 << 24))
        packet.update(miner_hotkey="hk-0", challenge_id="chal-from-another-competition")
        phantom_packets.append(game.store.put(json.dumps(packet).encode(), ArtifactKind.SCORE_PACKET).digest)
    phantom = Finalist(hotkey="hk-0", uid=200, coldkey="ck-phantom", score=1.0,
                       packet_digests=tuple(phantom_packets), audit_bundle_digests=real.audit_bundle_digests,
                       output_digests=("7" * 64,), repo_account="example.invalid/hk-0", tree_sha="9" * 40)  # fmt: skip
    candidates = automatic_order([*job.candidates, phantom])
    finalists = select_finalists(candidates, count=3, podium_min_score=0.3)
    assert "hk-0" in {f.hotkey for f in finalists}  # it would take a seat
    outputs = {**job.outputs, **{("hk-0", item[0]): None for item in job.items}}
    job = dataclasses.replace(job, candidates=candidates, finalists=finalists, outputs=outputs)
    listening_stage.record_plan(game.conn, COMPETITION_ID, listening_stage.render_plan(job, WavOnlyDecoder()),
                                game.scored_at + timedelta(minutes=5))  # fmt: skip
    listening_stage.register_votes(game.conn, COMPETITION_ID, sheets(game, [f.hotkey for f in finalists]),
                                   operator="op", work_dir=game.work, now=game.scored_at + timedelta(hours=1))  # fmt: skip
    completed_at = complete_and_publish(game)
    with pytest.raises(CompetitionEvidenceError, match="is not of this competition's item, entry, packet and output"):
        build_competition_epoch_evidence(
            game.conn, competition_id=COMPETITION_ID, census_by_hotkey=game.census, store=game.store,
            tokenomics=game.tokenomics, through_time=completed_at,
        )  # fmt: skip


def test_the_field_is_fixed_while_the_plan_is_rendered_and_a_late_plan_is_not_recorded(tmp_path):
    game = scored_competition(tmp_path, entries=FOUR)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    job = listening_stage.prepare_plan(
        game.conn, COMPETITION_ID, identities={n.hotkey: (n.uid, n.coldkey) for n in game.chain.neurons()},
        census_block=game.chain.finalized_block(), inputs_dir=game.inputs, outputs_dir=game.outputs,
        work_dir=game.work, now=game.scored_at + timedelta(minutes=5), store=game.store,
    )  # fmt: skip
    # while the mixes are rendered, no reject and no other listeners
    assert "being made" in listening_stage.reject_refusal(game.conn, COMPETITION_ID)
    with pytest.raises(listening_stage.ListeningStageError, match="listeners are fixed"):
        listening_stage.register_listeners(game.conn, COMPETITION_ID, ["L4", "L5", "L6"], operator="op",
                                           now=game.scored_at)  # fmt: skip
    payload = listening_stage.render_plan(job, WavOnlyDecoder())
    # rendering ended after the round's deadline: nothing is recorded, nobody is placed
    deadline = listening_deadline(game.conn, COMPETITION_ID, game.manifest)
    assert listening_stage.record_plan(game.conn, COMPETITION_ID, payload, deadline) is False
    evidence, log, _audit = finalize_and_audit(game, complete_and_publish(game))
    assert evidence.competition_input.listening.outcome == "no_plan"


def test_votes_registration_can_be_made_again_after_a_half_done_attempt(tmp_path):
    game = scored_competition(tmp_path, entries=FOUR)
    listening_stage.register_listeners(game.conn, COMPETITION_ID, LISTENERS, operator="op", now=game.scored_at)
    build_plan(game, game.scored_at)
    votes = sheets(game, ["hk-c", "hk-b", "hk-a"])
    folder = plan_folder(game.work, COMPETITION_ID)
    # a first attempt wrote the file and stopped before the event was recorded
    (folder / "votes.json").write_bytes(votes)
    taken = listening_stage.register_votes(game.conn, COMPETITION_ID, votes, operator="op", work_dir=game.work,
                                           now=game.scored_at + timedelta(hours=1))  # fmt: skip
    assert taken["votes_sha256"] == hashlib.sha256(votes).hexdigest()
    assert not (folder / "votes.json.registering").exists()


def test_the_mixes_are_made_with_the_committed_decoder_only():
    class Client:
        def __init__(self, stated):
            self.stated = stated

        def dubbing_runtime(self):
            return self.stated

    class Decoder:
        def identity(self):
            return {"tool": "ffmpeg", "version": "ffmpeg version 9.0.2", "build_sha256": "a" * 64}

    ok = {"digest": "r" * 64, "attestation": {"decoder": Decoder().identity()}}
    listening_stage.require_committed_decoder(Client(ok), Decoder(), "r" * 64)
    with pytest.raises(listening_stage.ListeningStageError, match="not the competition's"):
        listening_stage.require_committed_decoder(Client(ok), Decoder(), "s" * 64)
    other = {"digest": "r" * 64, "attestation": {"decoder": {**Decoder().identity(), "build_sha256": "b" * 64}}}
    with pytest.raises(listening_stage.ListeningStageError, match="listening_ffmpeg_path"):
        listening_stage.require_committed_decoder(Client(other), Decoder(), "r" * 64)
    with pytest.raises(listening_stage.ListeningStageError, match="cannot state"):
        listening_stage.require_committed_decoder(object(), Decoder(), "r" * 64)
