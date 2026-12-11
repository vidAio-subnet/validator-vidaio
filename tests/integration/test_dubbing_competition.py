"""A dubbing competition end to end, in process: the manifest anchors the rules, the
languages and the measurement runtime; the item commitment binds the two bundles; the
scoring client asks the worker with the manifest's parameters; the worker measures the
entry's voice track with the stand-in tool; the packet travels through the audit bundle,
the epoch evidence and the published log; and an auditor measures the same bytes again
and agrees. Then the same audit is shown to catch a packet that is not what it measures.

The auditor here is a machine of its own: its tool, its models and its lock are a
separate install in another folder, built from nothing the validator's worker holds. And
an auditor that cannot make the measurement (no tool, another runtime, another reading of
the item's own original) reports the item as not verified, never as a fault.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.scoring_worker.dubbing_support import (
    LINES,
    RULES,
    OtherReading,
    bursts,
    dubbing_backends,
    ingest,
    sha256_of,
    write_voice,
)
from vidaio.audit.recompute import ARTIFACT_MISSING
from vidaio.scoring_worker.dubbing_pipeline import DubbingScoring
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
    merkle_proof,
    merkle_root,
    reward_parameter_digest,
    sha256_hex,
    verify_bundle,
)
from vidaio.audit.recompute import DUBBING_VERDICT_AT_LIMIT, CompetitionAuditContext
from vidaio.auditor import Auditor, AuditorConfig, InMemoryBundleSource, ItemVerdictKind, SamplePolicy
from vidaio.auditor.recomputer import RealScoreRecomputer
from vidaio.authority import EpochFinalizer, build_audit_manifest
from vidaio.chain.adapter import ChainNeuron, InMemoryChain
from vidaio.competition import (
    CompetitionManifest,
    LifecycleEngine,
    dubbing_item_commitment,
    migrate,
)
from vidaio.competition import repository as repo
from vidaio.competition.epoch_evidence import CompetitionEvidenceError, build_competition_epoch_evidence
from vidaio.competition.interfaces import BatchItem, BatchOutput
from vidaio.competition.orchestrator import HttpScoringClient
from vidaio.competition.orchestrator.persistence import record_submission_archived
from vidaio.competition.states import Phase
from vidaio.core import connect
from vidaio.epoch import EpochLog, MinerCensusEntry
from vidaio.scoring import ItemScore, ScoringConfig
from vidaio.scoring.dubbing_formula import DubbingBreakdown, rules_json
from vidaio.scoring_worker import ScoringBackends, ScoringWorkerConfig, effective_scorer_version
from vidaio.scoring_worker.dubbing_ingest import competition_problems, manifest_values
from vidaio.scoring_worker.service import _score_sync
from vidaio.services.protocol import (
    SCORER_RUNTIME_BACKEND_PREFIX,
    SCORER_RUNTIME_COMMITMENT_SCHEMA,
    ScoreRequest,
)
from vidaio.tokenomics.config import TokenomicsConfig
from vidaio.tokenomics.state import EmissionState, MinerSnapshot

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
COMPETITION_ID = "comp-dubbing-economics"
CHALLENGE_ID = "chal-dubbing-economics"
THRESHOLD_COMMITMENT = "f" * 64
HOTKEY = "hk-dubbing-winner"
RESULT_RULES = {"crown_margin": 0.05, "crown_min_score": 0.70, "podium_min_score": 0.30}


@dataclass
class Worker:
    """An in-process scoring worker (fake backends for the other tracks, the dubbing
    pipeline on the stand-in tool) with a self-consistent runtime identity."""

    config: ScoringWorkerConfig
    backends: ScoringBackends
    attestation: dict[str, Any]
    scorer_version: str
    measure_runtime: str

    def health(self) -> dict[str, Any]:
        return {
            "scorer_version": self.scorer_version,
            "runtime_commitment": {
                "digest": hashlib.sha256(canonical_json_bytes(self.attestation)).hexdigest(),
                "attestation": self.attestation,
            },
        }

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/healthz":
                return httpx.Response(200, json=self.health())
            body = ScoreRequest.model_validate_json(request.content)
            item = _score_sync(body, self.config, ScoringConfig(), self.backends, self.scorer_version)
            packet = item.to_json()
            return httpx.Response(
                200,
                json={
                    "item_score_json": packet,
                    "packet_digest": hashlib.sha256(packet.encode("utf-8")).hexdigest(),
                },
            )

        return httpx.MockTransport(handler)


ATTESTATION = {
    "schema": SCORER_RUNTIME_COMMITMENT_SCHEMA,
    "payout_backends": {"probe": "role-keyed-fake/1"},
}


def own_backends(tool_dir: Path) -> ScoringBackends:
    """A machine's own scoring backends: the stand-in tool, its models and its lock
    installed under ``tool_dir``, and nothing shared with any other machine's."""
    stamp = SCORER_RUNTIME_BACKEND_PREFIX + hashlib.sha256(canonical_json_bytes(ATTESTATION)).hexdigest()
    return replace(
        dubbing_backends(tool_dir),
        versions={**ATTESTATION["payout_backends"], "runtime": stamp},
        runtime_attestation=ATTESTATION,
    )


def make_worker(tmp_path: Path) -> Worker:
    config = ScoringWorkerConfig(backend="fake", work_dir=tmp_path / "scorer-work", request_timeout=120.0)
    attestation = ATTESTATION
    backends = own_backends(tmp_path / "tool")
    return Worker(
        config=config,
        backends=backends,
        attestation=attestation,
        scorer_version=effective_scorer_version(config, ScoringConfig(), runtime_attestation=attestation),
        measure_runtime=backends.dubbing.runtime_commitment(),
    )


def dubbing_block(worker: Worker, **changes: Any) -> dict[str, Any]:
    return {
        "rules": RULES.model_dump(mode="json"),
        "languages": ["es"],
        "measure_runtime": worker.measure_runtime,
        "original_max_failed_share": 0.0,
        **changes,
    }


def make_manifest(worker: Worker, *, served: str, scoring: str, **changes: Any) -> CompetitionManifest:
    commitment = dubbing_item_commitment(
        competition_id=COMPETITION_ID, item_index=0, input_sha256=served,
        reference_sha256=scoring, language="es",
    )  # fmt: skip
    payload = {
        "competition_id": COMPETITION_ID,
        "track": "dubbing",
        "start_time": T0 + timedelta(hours=1),
        "enrollment_deadline": T0 + timedelta(hours=2),
        "finalization_time": T0 + timedelta(hours=3),
        "end_time": T0 + timedelta(hours=4),
        "minimum_alpha_stake": 1.0,
        "scoring_factors": {"quality": 1.0, "cost_efficiency": 0.0, "length_coverage": 0.0},
        "vmaf_threshold": 90.0,
        "sealed_vmaf_variants": [90.0],
        "allowed_gpus": ["L4"],
        "evaluation_item_commitments": [commitment],
        "evaluation_batch_size": {"min": 1, "max": 1},
        "scoring_seed_commitment": "a" * 64,
        "container_size_limit_gb": 25.0,
        "scoring_version": worker.scorer_version,
        "baseline": None,
        "result_rules": RESULT_RULES,
        "dubbing": dubbing_block(worker),
    }
    payload.update(changes)
    return CompetitionManifest.model_validate(payload)


@dataclass
class Run:
    worker: Worker
    manifest: CompetitionManifest
    store: Any
    conn: Any
    chain: InMemoryChain
    tokenomics: TokenomicsConfig
    packet: ItemScore
    packet_bytes: bytes
    bundle: Any
    refs: dict[str, Any]
    completed_at: datetime
    request_params: dict[str, Any]


def run_competition(
    tmp_path: Path, *, voice_lines: set[int] = frozenset({0, 1, 3}), bundle_language: str = "es"
) -> Run:
    """One contender from the manifest to a completed competition with its evidence.
    ``bundle_language`` is what the audit bundle claims the item's language is."""
    tokenomics = TokenomicsConfig(competition_emissions_enabled=True)
    worker = make_worker(tmp_path)
    # the item is brought in by the worker's own tool: its original measured and sealed
    ingested = ingest(tmp_path / "item", worker.backends.dubbing, video=True)
    assert ingested.measure_runtime == worker.measure_runtime
    assert ingested.flags == ()
    item = ingested.files
    voice = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only=set(voice_lines)))
    manifest = make_manifest(worker, served=item.served_sha256, scoring=item.scoring_sha256)
    # what the manifest takes from the ingested items is what it was written with
    values = manifest_values(COMPETITION_ID, [ingested])
    assert values["evaluation_item_commitments"] == manifest.evaluation_item_commitments
    assert (values["languages"], values["measure_runtime"]) == (["es"], worker.measure_runtime)
    assert competition_problems([ingested], rules=RULES) == []

    # the orchestrator's digest-named pools: what the scoring client points the worker at
    inputs, outputs = tmp_path / "pool-in", tmp_path / "pool-out"
    inputs.mkdir()
    outputs.mkdir()
    shutil.copyfile(item.served_path, inputs / item.served_sha256)
    shutil.copyfile(item.scoring_path, inputs / item.scoring_sha256)
    voice_sha = sha256_of(voice)
    shutil.copyfile(voice, outputs / voice_sha)

    store = make_store(
        AuditConfig(backend="local", local_root=tmp_path / "audit", allow_plaintext_holdout=True)
    )
    input_ref = store.put(item.served_path.read_bytes(), ArtifactKind.CHALLENGE_INPUT)
    reference_ref = store.put(item.scoring_path.read_bytes(), ArtifactKind.REFERENCE_ORIGINAL)
    output_ref = store.put(voice.read_bytes(), ArtifactKind.MINER_OUTPUT)
    archive_ref = store.put(b"sealed-contender-source-archive", ArtifactKind.SUBMISSION_ARCHIVE)
    manifest_ref = store.put(manifest.canonical_json().encode("utf-8"), ArtifactKind.MANIFEST)
    assert (input_ref.digest, reference_ref.digest) == (item.served_sha256, item.scoring_sha256)

    conn = connect(":memory:")
    migrate(conn)
    repo.insert_competition(conn, manifest, T0)
    commitment = build_competition_commitment(
        CompetitionCommitment(
            manifest_digest=manifest.manifest_digest(),
            baseline_version=None,
            baseline_artifact_digest=None,
            baseline_provenance_digest=None,
            baseline_tree_digest=None,
            baseline_image_digest=None,
            dataset_selection_seed_commitment=manifest.scoring_seed_commitment,
            reward_param_digest=reward_parameter_digest(tokenomics),
        )
    )
    store.put(commitment.canonical_json, ArtifactKind.MANIFEST)
    anchor_at = T0 + timedelta(minutes=1)
    chain = InMemoryChain(
        _neurons=[
            ChainNeuron(uid=42, hotkey=HOTKEY, coldkey="ck", ip="203.0.113.42",
                        alpha_stake=10.0, emission=0.0)
        ],
        _block=10_000,
        anchored=[commitment.payload],
        _anchor_blocks=[10],
        block_time_anchor=(10, anchor_at),
    )  # fmt: skip
    engine = LifecycleEngine()
    engine.mark_commitment_anchored(
        conn,
        COMPETITION_ID,
        commitment.root,
        anchor_at,
        onchain_evidence={
            "root": commitment.root,
            "anchor_netuid": 85,
            "payload_hex": commitment.payload.hex(),
            "payload_digest": sha256_hex(commitment.payload),
            "anchor_block": 10,
            "anchor_block_hash": chain.block_hash(10),
            "finalized_block": 10,
            "archive_verified": True,
        },
    )
    engine.tick(conn, manifest.start_time)
    contender_id = repo.enroll_contender(
        conn, COMPETITION_ID, hotkey=HOTKEY,
        repo_url="https://example.invalid/vidaio/contender",
        commit_sha="e" * 40, tree_sha="1" * 40, stake=10.0, now=T0,
    )  # fmt: skip
    repo.set_contender_image_digest(conn, contender_id, "3" * 64, T0)
    repo.set_contender_status(conn, contender_id, "BUILT", T0)
    record_submission_archived(
        conn, COMPETITION_ID, contender_id, archive_ref.digest, archive_ref.byte_size, T0
    )
    item_id = repo.add_evaluation_item(
        conn, COMPETITION_ID, item_index=0,
        input_sha256=item.served_sha256, input_bytes=item.served_bytes,
        reference_sha256=item.scoring_sha256, reference_bytes=item.scoring_bytes,
        threshold_commitment=THRESHOLD_COMMITMENT, challenge_id=CHALLENGE_ID, now=T0,
    )  # fmt: skip

    # the scoring client: parameters from the anchored manifest, the packet bound to the request
    seen: dict[str, Any] = {}
    transport = worker.transport()

    def recording(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/score":
            seen["params"] = json.loads(request.content)["params"]
            seen["timeout"] = request.extensions["timeout"]
        return transport.handler(request)

    client = HttpScoringClient(
        "http://scoring.test", conn, inputs_dir=inputs, outputs_dir=outputs,
        transport=httpx.MockTransport(recording),
        allow_noncanonical_runtime_for_report_or_tests=True,
    )  # fmt: skip
    score_packet = client.score_item(
        COMPETITION_ID,
        contender_id,
        BatchItem(item_id=item_id, item_index=0, input_sha256=item.served_sha256,
                  input_bytes=item.served_bytes),
        BatchOutput(item_id=item_id, output_sha256=voice_sha, output_bytes=voice.stat().st_size),
    )  # fmt: skip
    # the call was given time by the item's size (4 lines, 6 s), not the client's one timeout
    assert seen["timeout"]["read"] == 1600.0 + 480.0 * len(LINES) + 20.0 * 6.0
    packet_bytes = score_packet.packet_bytes
    packet = ItemScore.model_validate_json(packet_bytes)
    packet_ref = store.put(packet_bytes, ArtifactKind.SCORE_PACKET)

    binding = CompetitionItemBinding(
        item_index=0,
        input_sha256=item.served_sha256,
        reference_sha256=item.scoring_sha256,
        dubbing_language=bundle_language,
        item_commitment=(manifest.evaluation_item_commitments or [])[0],
    )
    bundle = build_bundle(
        challenge_id=CHALLENGE_ID, item_id=item.served_sha256, miner_hotkey=HOTKEY,
        commitment_hash=THRESHOLD_COMMITMENT, stage=LifecycleStage.COMPETITION_SEALED,
        challenge_input=input_ref, reference_original=reference_ref,
        miner_output=output_ref, manifest=manifest_ref, score_packet=packet_ref,
        competition_item=binding, execution_image_digest="3" * 64,
        scorer_version=worker.scorer_version,
        backend_versions=dict(packet.backend_versions),
        created_at=(T0 + timedelta(hours=5)).isoformat(),
    )  # fmt: skip
    bundle_ref = store.put(
        canonical_json_bytes(bundle.model_dump(mode="json")), ArtifactKind.AUDIT_BUNDLE
    )
    performance_id = repo.record_item_score(
        conn, COMPETITION_ID, contender_id=contender_id, item_id=item_id,
        packet_bytes=packet_bytes, output_bytes=output_ref.byte_size,
        now=T0 + timedelta(hours=5),
    )  # fmt: skip
    repo.set_audit_bundle_digest(conn, performance_id, bundle_ref.digest)
    completed_at = T0 + timedelta(hours=6)
    repo.set_status(conn, COMPETITION_ID, Phase.COMPLETED, completed_at)
    repo.record_event(
        conn, COMPETITION_ID, "phase_transition", completed_at,
        from_phase=Phase.AWAITING_END_TIME, to_phase=Phase.COMPLETED,
    )  # fmt: skip
    store.release(reference_ref)
    return Run(
        worker=worker, manifest=manifest, store=store, conn=conn, chain=chain,
        tokenomics=tokenomics, packet=packet, packet_bytes=packet_bytes, bundle=bundle,
        refs={"input": input_ref, "reference": reference_ref, "output": output_ref,
              "manifest": manifest_ref, "packet": packet_ref, "archive": archive_ref},
        completed_at=completed_at, request_params=seen["params"],
    )  # fmt: skip


def auditor_for(run_or_worker: Any, tmp_path: Path, backends: ScoringBackends | None = None) -> RealScoreRecomputer:
    """An auditor's own recomputer: the same scorer composition on a machine of its own.
    Its tool, models and lock are installed under its own folder; nothing of the
    validator's worker is handed to it (``backends`` replaces that install in a test of
    an auditor that cannot measure)."""
    worker = getattr(run_or_worker, "worker", run_or_worker)
    if backends is None:
        backends = own_backends(tmp_path / "auditor-tool")
        assert backends.dubbing is not worker.backends.dubbing
        assert backends.dubbing.measure is not worker.backends.dubbing.measure
    return RealScoreRecomputer(
        worker.config.model_copy(update={"work_dir": tmp_path / "auditor-work"}),
        backends,
        allow_noncanonical_pre_marker_build_or_test_runtime=True,
    )


def audit_context(run: Run, **changes: Any) -> CompetitionAuditContext:
    item = run.bundle.competition_item
    values = dict(
        competition_id=COMPETITION_ID,
        track="dubbing",
        manifest_digest=run.manifest.manifest_digest(),
        threshold_commitment=THRESHOLD_COMMITMENT,
        item_index=0,
        input_sha256=item.input_sha256,
        reference_sha256=item.reference_sha256,
        item_commitment=item.item_commitment,
        dubbing_language="es",
    )
    values.update(changes)
    return CompetitionAuditContext(**values)


def verify(run: Run, recomputer: Any, *, bundle: Any = None, context: CompetitionAuditContext | None = None):
    bundle = bundle or run.bundle
    leaves = [bundle.score_packet.digest]
    return verify_bundle(
        bundle,
        run.store,
        recomputer,
        expected_bundle_digest=bundle.bundle_digest(),
        expected_miner_hotkey=HOTKEY,
        require_expected_miner=True,
        published_root=merkle_root(leaves),
        inclusion_proof=merkle_proof(leaves, bundle.score_packet.digest),
        strict=True,
        competition_context=context or audit_context(run),
    )


def with_packet(run: Run, item: ItemScore) -> Any:
    """The run's bundle around another packet (as an authority that edited it would publish)."""
    packet_ref = run.store.put(item.to_json().encode("utf-8"), ArtifactKind.SCORE_PACKET)
    return run.bundle.model_copy(update={"score_packet": packet_ref})


# --- the whole way through --------------------------------------------------------------


def test_a_dubbing_result_travels_from_the_manifest_to_a_clean_audit(tmp_path: Path) -> None:
    run = run_competition(tmp_path)

    # the scoring client sent what the manifest anchors, nothing of its own
    assert run.request_params == {
        "language": "es",
        "rules": rules_json(RULES),
        "measure_runtime": run.worker.measure_runtime,
    }
    packet = run.packet
    assert packet.track == "dubbing" and packet.gate_passed and packet.score == 1.0
    assert isinstance(packet.breakdown, DubbingBreakdown)
    assert packet.breakdown.measure_runtime == run.manifest.dubbing.measure_runtime
    assert len(packet.breakdown.lines) == len(LINES)

    # epoch evidence: the item with its two bundles and its language, the subject, the result
    evidence = build_competition_epoch_evidence(
        run.conn,
        competition_id=COMPETITION_ID,
        census_by_hotkey={HOTKEY: MinerCensusEntry(uid=42, hotkey=HOTKEY, coldkey="ck", ip="203.0.113.42")},
        store=run.store,
        tokenomics=run.tokenomics,
        through_time=run.completed_at,
    )
    assert evidence is not None
    comp_input = evidence.competition_input
    assert comp_input.track == "dubbing"
    item = comp_input.items[0]
    assert item.dubbing_language == "es"
    assert (item.input_sha256, item.reference_sha256) == (
        run.refs["input"].digest, run.refs["reference"].digest
    )  # fmt: skip
    assert item._canonical_obj()["dubbing_language"] == "es"
    assert [s.role for s in comp_input.subjects] == ["contender"]
    assert evidence.packet_scores[comp_input.subjects[0].packet_digests[0]] == 1.0
    assert run.store.is_released(run.refs["archive"])  # the winner's source is public

    # the published log
    audit_manifest = build_audit_manifest(
        evidence.scored_items, store=run.store, competition_input=comp_input
    )
    snapshots = (
        MinerSnapshot(uid=42, hotkey=HOTKEY, coldkey="ck", ip="203.0.113.42",
                      track="compression", accumulate_score=0.0, alpha_stake=10.0),
    )  # fmt: skip
    log = EpochFinalizer(run.tokenomics, scorer_version=run.worker.scorer_version).build_log(
        epoch_id=1, close_block=359, snapshots=snapshots, burn_uid=94,
        audit_manifest=audit_manifest, now=run.completed_at,
        competition_result=evidence.result,
        competition_packet_scores=evidence.packet_scores,
    )  # fmt: skip
    assert log.reward_window_state.kind is EmissionState.CROWN
    assert log.reward_window_state.podium_hotkeys == (HOTKEY,)
    reparsed = EpochLog.from_json(log.to_json())
    assert reparsed.log_digest() == log.log_digest()
    logged = reparsed.audit_manifest.competition_input
    assert logged.track == "dubbing" and logged.items[0].dubbing_language == "es"
    assert b'"dubbing_language":"es"' in log.to_json()

    # the auditor: its own measurement of the same bytes, item by item
    source = InMemoryBundleSource()
    source.add(run.bundle)
    audit = Auditor(
        AuditorConfig(auditor_hotkey="auditor-dubbing", tokenomics=run.tokenomics, burn_uid=94),
        source,
        chain=run.chain,
    ).audit_epoch(log, run.store, SamplePolicy(sample_rate=1.0), auditor_for(run, tmp_path), run.completed_at)
    competition = [v for v in audit.item_verdicts if v.source == "competition"]
    assert competition and all(v.verdict is ItemVerdictKind.PASS for v in competition), [
        (v.code, v.detail) for v in competition
    ]
    failures = [
        (v.source, v.code, v.detail)
        for v in audit.earning_verdicts
        if v.verdict is not ItemVerdictKind.PASS and v.source.startswith("competition")
    ]
    assert not failures, failures
    economics = [v for v in audit.earning_verdicts if v.source == "competition-economics"]
    assert economics and all(v.verdict is ItemVerdictKind.PASS for v in economics)


def test_an_auditor_recomputes_the_packet_from_the_released_bundles(tmp_path: Path) -> None:
    run = run_competition(tmp_path)
    recomputer = auditor_for(run, tmp_path)
    # another install in another folder, and the same runtime: the commitment is of what
    # the tool is, not of where it lies
    mine, theirs = recomputer._backends.dubbing, run.worker.backends.dubbing
    assert mine.measure._package_dir != theirs.measure._package_dir
    assert mine.runtime_commitment() == theirs.runtime_commitment() == run.manifest.dubbing.measure_runtime
    report = verify(run, recomputer)
    assert report.passed, [(f.name, f.code, f.reason) for f in report.failures()]
    names = {check.name for check in report.checks}
    assert {"dubbing_lines_recompute", "competition_manifest_commitment", "score_recompute:score"} <= names

    # a context that names another scoring bundle, or another language, opens no commitment
    for forged in (audit_context(run, reference_sha256="e" * 64), audit_context(run, dubbing_language="fr")):
        refused = verify(run, recomputer, context=forged)
        assert any(f.code == "COMPETITION_MANIFEST_INVALID" for f in refused.failures())


def test_an_entry_that_failed_before_measurement_recomputes_to_the_same_failure(tmp_path: Path) -> None:
    # the entry's file is not sound: the packet says so, and so does the auditor
    run = run_competition(tmp_path)
    junk = tmp_path / "junk"
    junk.write_bytes(b"not a voice track" * 100)
    output_ref = run.store.put(junk.read_bytes(), ArtifactKind.MINER_OUTPUT)
    request = ScoreRequest(
        track="dubbing", challenge_id=CHALLENGE_ID, item_id=run.refs["input"].digest,
        miner_hotkey=HOTKEY,
        reference_path=str(tmp_path / "pool-in" / run.refs["reference"].digest),
        reference_digest=run.refs["reference"].digest,
        miner_input_path=str(tmp_path / "pool-in" / run.refs["input"].digest),
        miner_input_digest=run.refs["input"].digest,
        output_path=str(junk), output_digest=output_ref.digest,
        params=run.request_params, scorer_version=run.worker.scorer_version,
    )  # fmt: skip
    failed = _score_sync(request, run.worker.config, ScoringConfig(), run.worker.backends,
                         run.worker.scorer_version)  # fmt: skip
    assert not failed.gate_passed and failed.violations[0].code == "VOICE_TRACK_FORMAT"
    bundle = with_packet(run, failed).model_copy(update={"miner_output": output_ref})
    report = verify(run, auditor_for(run, tmp_path), bundle=bundle)
    assert report.passed, [(f.name, f.code, f.reason) for f in report.failures()]


# --- an auditor that cannot make the measurement ----------------------------------------


def _not_verified(report: Any) -> str:
    """The report's one finding is the recompute, skipped: not a fault, not a pass. As
    an item verdict that is SKIP. Returns the reason."""
    assert not report.passed  # strict mode never passes it as clean
    assert [(c.name, c.code, c.skipped) for c in report.failures()] == [
        ("score_recompute", ARTIFACT_MISSING, True)
    ]
    verdict, _code, detail = Auditor._verdict_from(report)
    assert verdict is ItemVerdictKind.SKIP
    return detail


def test_an_auditor_without_the_tool_reports_the_item_as_not_verified(tmp_path: Path) -> None:
    run = run_competition(tmp_path)
    without = replace(own_backends(tmp_path / "auditor-tool"), dubbing=None)
    recomputer = auditor_for(run, tmp_path, without)
    # the probe says so before any media is touched (what the auditor's service asks first)
    reason = recomputer.unsupported_reason(run.bundle, {ArtifactKind.SCORE_PACKET: run.packet_bytes})
    assert reason is not None and "not configured on this auditor" in reason
    assert "not configured on this auditor" in _not_verified(verify(run, recomputer))

    # a tool that is there and cannot be identified (its models are gone) is the same
    broken = own_backends(tmp_path / "broken-tool")
    shutil.rmtree(tmp_path / "broken-tool" / "models")
    recomputer = auditor_for(run, tmp_path, broken)
    assert "cannot be identified on this auditor" in _not_verified(verify(run, recomputer))


def test_an_auditor_under_another_runtime_reports_the_item_as_not_verified(tmp_path: Path) -> None:
    run = run_competition(tmp_path)
    # the auditor's tool is another build: one file of it differs
    other = own_backends(tmp_path / "other-tool")
    tool_file = tmp_path / "other-tool" / "stand_in_measure" / "__main__.py"
    tool_file.write_text(tool_file.read_text() + "\n# another build\n")
    assert other.dubbing.runtime_commitment() != run.worker.measure_runtime
    reason = _not_verified(verify(run, auditor_for(run, tmp_path, other)))
    assert "dubbing_runtime_mismatch" in reason
    # ...even for a packet that is plainly not what the worker measured: an auditor that
    # cannot measure has nothing to hold it against, and says only that
    forged = run.packet.model_copy(update={"score": 0.5, "metrics": {**run.packet.metrics, "final_score": 0.5}})
    report = verify(run, auditor_for(run, tmp_path, other), bundle=with_packet(run, forged))
    assert not any(c.code == "SCORE_MISMATCH" and not c.skipped for c in report.failures())
    assert any(c.name == "score_recompute" and c.skipped for c in report.failures())


def test_an_auditor_that_reads_the_original_otherwise_reports_the_item_as_not_verified(
    tmp_path: Path,
) -> None:
    run = run_competition(tmp_path)
    own = own_backends(tmp_path / "auditor-tool")
    drifting = OtherReading(own.dubbing.measure)
    backends = replace(own, dubbing=DubbingScoring(measure=drifting, decoder=own.dubbing.decoder))
    assert backends.dubbing.runtime_commitment() == run.worker.measure_runtime
    reason = _not_verified(verify(run, auditor_for(run, tmp_path, backends)))
    assert "dubbing_original_mismatch" in reason
    # it measured the item's original itself, found another reading than the sealed one,
    # and went no further: the entry's track was never held against a yardstick this
    # machine does not reproduce
    assert drifting.original_runs == 1


# --- what the audit catches -------------------------------------------------------------


def _edited(packet: ItemScore, *, line: int, value: str, to: float | None, rescored: bool) -> ItemScore:
    """The packet with one line value changed; ``rescored`` also redoes its own verdicts
    and score from the changed value, as a careful forger would."""
    from vidaio.scoring.dubbing_formula import rescore

    lines = list(packet.breakdown.lines)
    lines[line] = lines[line].model_copy(update={"values": {**lines[line].values, value: to}})
    breakdown = packet.breakdown.model_copy(update={"lines": tuple(lines)})
    if rescored:
        breakdown = rescore(breakdown, RULES)
    metrics = {**packet.metrics, "final_score": breakdown.final}
    return packet.model_copy(update={"breakdown": breakdown, "metrics": metrics, "score": breakdown.final})


def test_a_packet_whose_values_are_not_the_measured_ones_fails(tmp_path: Path) -> None:
    # the entry spoke too quietly on every line for the likeness limit: voice 0 of 2
    run = run_competition(tmp_path, voice_lines={0, 1, 3})
    quiet = write_voice(tmp_path / "quiet.wav", bursts(LINES, rate=48000, only={0, 1, 3}, level=0.05))
    output_ref = run.store.put(quiet.read_bytes(), ArtifactKind.MINER_OUTPUT)
    request = ScoreRequest(
        track="dubbing", challenge_id=CHALLENGE_ID, item_id=run.refs["input"].digest,
        miner_hotkey=HOTKEY,
        reference_path=str(tmp_path / "pool-in" / run.refs["reference"].digest),
        reference_digest=run.refs["reference"].digest,
        miner_input_path=str(tmp_path / "pool-in" / run.refs["input"].digest),
        miner_input_digest=run.refs["input"].digest,
        output_path=str(quiet), output_digest=output_ref.digest,
        params=run.request_params, scorer_version=run.worker.scorer_version,
    )  # fmt: skip
    honest = _score_sync(request, run.worker.config, ScoringConfig(), run.worker.backends,
                         run.worker.scorer_version)  # fmt: skip
    assert honest.breakdown.lines[0].values["voice.own"] == pytest.approx(0.535)
    # both lines the voice is counted on are under the limit: the aspect, and the score, are 0
    assert honest.breakdown.lines[0].passed["voice"] is False and honest.score == 0.0
    recomputer = auditor_for(run, tmp_path)

    def audit(packet: ItemScore):
        bundle = with_packet(run, packet).model_copy(update={"miner_output": output_ref})
        return verify(run, recomputer, bundle=bundle)

    assert audit(honest).passed

    # the likeness written up over the limit, verdicts and score redone to match
    forged = _edited(honest, line=0, value="voice.own", to=0.9, rescored=True)
    assert forged.score > honest.score
    report = audit(forged)
    reasons = {f.name: f.reason for f in report.failures()}
    assert "line 0 voice.own: packet 0.9, recompute 0.535" in reasons["dubbing_lines_recompute"]
    assert "score_recompute:score" in reasons  # nothing excuses the higher score

    # the score raised with the values left alone
    raised = honest.model_copy(update={"score": 1.0, "metrics": {**honest.metrics, "final_score": 1.0}})
    report = audit(raised)
    assert "final_score metric is not its breakdown's final" in {
        f.name: f.reason for f in report.failures()
    }["dubbing_lines_recompute"]

    # a verdict flipped by hand
    lines = list(honest.breakdown.lines)
    lines[0] = lines[0].model_copy(update={"passed": {**lines[0].passed, "voice": True}})
    flipped = honest.model_copy(update={"breakdown": honest.breakdown.model_copy(update={"lines": tuple(lines)})})
    report = audit(flipped)
    assert "verdicts do not follow from its own values" in {
        f.name: f.reason for f in report.failures()
    }["dubbing_lines_recompute"]


def test_a_verdict_that_differs_at_a_stated_tolerance_is_reported_and_capped(tmp_path: Path) -> None:
    # Rules whose likeness limit sits a hair over what the entry measures (0.641): the
    # auditor measures 0.641 and fails the line; a packet that recorded 0.6418 passed it.
    # Without a tolerance in the manifest that packet is simply wrong. With one stated
    # (0.0015 for this value) both are readings the competition allows: the packet's
    # outcome stands up to the manifest's cap, and the audit never calls it clean.
    from vidaio.scoring.dubbing_formula import AspectRule, DubbingRules, LineCheck, rescore

    worker_rules = DubbingRules(
        aspects=(
            RULES.aspects[0],
            AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.6415),)),
        ),
        track=RULES.track,
    )
    worker = make_worker(tmp_path)
    # the actors themselves are under this limit on both lines it counts: rules like
    # these pass the ingest only because this test states a share that lets them
    item = ingest(tmp_path / "item", worker.backends.dubbing, rules=worker_rules,
                  original_max_failed_share=0.7).files  # fmt: skip
    voice = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only={0, 1, 3}))
    store = make_store(AuditConfig(backend="local", local_root=tmp_path / "audit", allow_plaintext_holdout=True))
    refs = {
        "input": store.put(item.served_path.read_bytes(), ArtifactKind.CHALLENGE_INPUT),
        "reference": store.put(item.scoring_path.read_bytes(), ArtifactKind.REFERENCE_ORIGINAL),
        "output": store.put(voice.read_bytes(), ArtifactKind.MINER_OUTPUT),
    }
    store.release(refs["reference"])
    request = ScoreRequest(
        track="dubbing", challenge_id=CHALLENGE_ID, item_id=item.served_sha256, miner_hotkey=HOTKEY,
        reference_path=str(item.scoring_path), reference_digest=item.scoring_sha256,
        miner_input_path=str(item.served_path), miner_input_digest=item.served_sha256,
        output_path=str(voice), output_digest=refs["output"].digest,
        params={"language": "es", "rules": rules_json(worker_rules),
                "measure_runtime": worker.measure_runtime},
    )  # fmt: skip
    measured = _score_sync(request, worker.config, ScoringConfig(), worker.backends, worker.scorer_version)
    assert measured.breakdown.lines[0].values["voice.own"] == 0.641
    assert measured.breakdown.lines[0].passed["voice"] is False  # under 0.6415

    # the packet as another machine might have written it: both lines a hair higher
    lines = list(measured.breakdown.lines)
    for index in (0, 3):
        lines[index] = lines[index].model_copy(
            update={"values": {**lines[index].values, "voice.own": 0.6418, "voice.margin": 0.5418}}
        )
    breakdown = rescore(measured.breakdown.model_copy(update={"lines": tuple(lines)}), worker_rules)
    assert breakdown.lines[0].passed["voice"] is True and breakdown.final == 1.0 > measured.score
    recorded = measured.model_copy(
        update={"breakdown": breakdown, "score": breakdown.final,
                "metrics": {**measured.metrics, "final_score": breakdown.final}}
    )  # fmt: skip
    recomputer = auditor_for(worker, tmp_path)

    def audit(packet: ItemScore, **stated: Any):
        """The audit of ``packet`` under a manifest that states ``stated`` for audits."""
        manifest = make_manifest(
            worker, served=item.served_sha256, scoring=item.scoring_sha256,
            dubbing=dubbing_block(worker, rules=worker_rules.model_dump(mode="json"),
                                  original_max_failed_share=0.7, **stated),
        )  # fmt: skip
        commitment = manifest.evaluation_item_commitments[0]
        bundle = build_bundle(
            challenge_id=CHALLENGE_ID, item_id=item.served_sha256, miner_hotkey=HOTKEY,
            commitment_hash=THRESHOLD_COMMITMENT, stage=LifecycleStage.COMPETITION_SEALED,
            challenge_input=refs["input"], reference_original=refs["reference"],
            miner_output=refs["output"],
            manifest=store.put(manifest.canonical_json().encode("utf-8"), ArtifactKind.MANIFEST),
            score_packet=store.put(packet.to_json().encode("utf-8"), ArtifactKind.SCORE_PACKET),
            competition_item=CompetitionItemBinding(
                item_index=0, input_sha256=item.served_sha256, reference_sha256=item.scoring_sha256,
                dubbing_language="es", item_commitment=commitment,
            ),
            execution_image_digest="3" * 64, scorer_version=worker.scorer_version,
            backend_versions=dict(packet.backend_versions),
            created_at=(T0 + timedelta(hours=5)).isoformat(),
        )  # fmt: skip
        context = CompetitionAuditContext(
            competition_id=COMPETITION_ID, track="dubbing", manifest_digest=manifest.manifest_digest(),
            threshold_commitment=THRESHOLD_COMMITMENT, item_index=0, input_sha256=item.served_sha256,
            reference_sha256=item.scoring_sha256, item_commitment=commitment, dubbing_language="es",
        )  # fmt: skip
        leaves = [bundle.score_packet.digest]
        return verify_bundle(
            bundle, store, recomputer, expected_bundle_digest=bundle.bundle_digest(),
            expected_miner_hotkey=HOTKEY, require_expected_miner=True,
            published_root=merkle_root(leaves),
            inclusion_proof=merkle_proof(leaves, bundle.score_packet.digest),
            strict=True, competition_context=context,
        )  # fmt: skip

    # the worker's own packet is clean, whatever the manifest states
    assert audit(measured).passed
    assert audit(measured, audit_tolerances={"voice.own": 0.0015}, audit_max_flips=2).passed

    # no tolerance stated (the default): a value that is not the measured one is a mismatch
    report = audit(recorded)
    failed = {f.name: f for f in report.failures()}
    assert failed["dubbing_lines_recompute"].code == "SCORE_MISMATCH"
    assert "line 0 voice.own: packet 0.6418, recompute 0.641 (tolerance 0.0)" in failed[
        "dubbing_lines_recompute"
    ].reason
    assert "score_recompute:score" in failed

    # the tolerance stated, and room for both verdicts: the packet's outcome stands and
    # the audit reports the item as not verified, with the lines named
    report = audit(recorded, audit_tolerances={"voice.own": 0.0015, "voice.margin": 0.0015},
                   audit_max_flips=2)  # fmt: skip
    assert not report.passed  # strict mode never passes it as clean
    assert [(c.name, c.code, c.skipped) for c in report.failures()] == [
        ("dubbing_lines_recompute", DUBBING_VERDICT_AT_LIMIT, True)
    ]
    reasons = {check.name: check.reason for check in report.checks}
    assert "2 verdict(s) differ from the recompute where a value lies within its stated tolerance" in reasons[
        "dubbing_lines_recompute"
    ]
    assert "line 0 voice" in reasons["dubbing_lines_recompute"]
    assert "line 3 voice" in reasons["dubbing_lines_recompute"]
    # the packet's own score stands for that reason, and says so
    assert reasons["score_recompute:score"] in reasons["dubbing_lines_recompute"]
    assert reasons["score_recompute:final_score"] == reasons["score_recompute:score"]

    # the same packet under a manifest that allows fewer such verdicts is disputed
    report = audit(recorded, audit_tolerances={"voice.own": 0.0015, "voice.margin": 0.0015},
                   audit_max_flips=1)  # fmt: skip
    failed = {f.name: f for f in report.failures()}
    assert failed["dubbing_lines_recompute"].code == "SCORE_MISMATCH"
    assert not failed["dubbing_lines_recompute"].skipped
    assert "over the manifest's cap of 1" in failed["dubbing_lines_recompute"].reason
    assert "score_recompute:score" in failed
    # ...as it is with the tolerance stated and no flip allowed at all (the default cap)
    report = audit(recorded, audit_tolerances={"voice.own": 0.0015, "voice.margin": 0.0015})
    assert "over the manifest's cap of 0" in {f.name: f.reason for f in report.failures()}[
        "dubbing_lines_recompute"
    ]

    # a flip claimed with a value OUTSIDE the stated tolerance is a mismatch
    lines = list(measured.breakdown.lines)
    lines[0] = lines[0].model_copy(update={"values": {**lines[0].values, "voice.own": 0.65}})
    too_far = rescore(measured.breakdown.model_copy(update={"lines": tuple(lines)}), worker_rules)
    forged = measured.model_copy(
        update={"breakdown": too_far, "score": too_far.final,
                "metrics": {**measured.metrics, "final_score": too_far.final}}
    )  # fmt: skip
    report = audit(forged, audit_tolerances={"voice.own": 0.0015}, audit_max_flips=2)
    assert {f.name for f in report.failures()} >= {"dubbing_lines_recompute", "score_recompute:score"}
    assert not any(f.skipped for f in report.failures())


def test_a_track_the_tool_failed_on_recomputes_to_the_same_failure_or_is_disputed(tmp_path: Path) -> None:
    # the tool falls over on this entry's track, twice, on a worker that measures the
    # item's own original: the packet records the entry's failure
    run = run_competition(tmp_path)
    crash = bursts(LINES, rate=48000, only={0, 1, 3})
    crash[0] = 0.123456  # what makes the stand-in fall over
    path = write_voice(tmp_path / "crash.wav", crash)
    output_ref = run.store.put(path.read_bytes(), ArtifactKind.MINER_OUTPUT)

    def request_for(voice: Path, digest: str) -> ScoreRequest:
        return ScoreRequest(
            track="dubbing", challenge_id=CHALLENGE_ID, item_id=run.refs["input"].digest,
            miner_hotkey=HOTKEY,
            reference_path=str(tmp_path / "pool-in" / run.refs["reference"].digest),
            reference_digest=run.refs["reference"].digest,
            miner_input_path=str(tmp_path / "pool-in" / run.refs["input"].digest),
            miner_input_digest=run.refs["input"].digest,
            output_path=str(voice), output_digest=digest,
            params=run.request_params, scorer_version=run.worker.scorer_version,
        )  # fmt: skip

    failed = _score_sync(request_for(path, output_ref.digest), run.worker.config, ScoringConfig(),
                         run.worker.backends, run.worker.scorer_version)  # fmt: skip
    assert not failed.gate_passed and failed.violations[0].code == "VOICE_TRACK_UNMEASURABLE"
    assert failed.metrics["dub_tool_failure"] == "crashed"
    # an auditor whose tool fails on it the same way agrees with the packet
    bundle = with_packet(run, failed).model_copy(update={"miner_output": output_ref})
    report = verify(run, auditor_for(run, tmp_path), bundle=bundle)
    assert report.passed, [(f.name, f.code, f.reason) for f in report.failures()]

    # a validator that writes the same failure for a track that CAN be measured is caught:
    # the auditor measures the track, and the packet's gate is not the recompute's
    good = tmp_path / "voice.wav"
    claimed = failed.model_copy(update={"content_digest": run.refs["output"].digest})
    lie = with_packet(run, claimed)
    report = verify(run, auditor_for(run, tmp_path / "second"), bundle=lie)
    assert not report.passed and good.exists()
    names = {f.name for f in report.failures()}
    assert "dubbing_lines_recompute" in names and "score_recompute:score" in names


def test_evidence_is_not_built_from_a_bundle_that_binds_another_language(tmp_path: Path) -> None:
    # the item is committed as Spanish; an audit bundle that says French binds another item
    run = run_competition(tmp_path, bundle_language="fr")
    with pytest.raises(CompetitionEvidenceError, match="dubbing item preimage"):
        build_competition_epoch_evidence(
            run.conn,
            competition_id=COMPETITION_ID,
            census_by_hotkey={HOTKEY: MinerCensusEntry(uid=42, hotkey=HOTKEY, coldkey="ck", ip="203.0.113.42")},
            store=run.store,
            tokenomics=run.tokenomics,
            through_time=run.completed_at,
        )


def test_an_auditor_whose_own_tool_fails_on_a_measured_track_reports_it_as_not_verified(tmp_path: Path) -> None:
    # the packet was measured; this auditor's runs of the tool on the same track run out
    # of time (a slower machine), while it measures the item's original in between. That
    # is the auditor's machine, not a finding against the packet: a skip, never a dispute
    from vidaio.scoring_worker.dubbing_backend import DubbingRunFailed

    run = run_competition(tmp_path)
    own = own_backends(tmp_path / "auditor-tool")

    class Slow:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def measure(self, **kwargs: Any) -> dict[str, Any]:
            raise DubbingRunFailed("timed_out", "the measurement did not finish in 300 s")

    backends = replace(own, dubbing=DubbingScoring(measure=Slow(own.dubbing.measure), decoder=own.dubbing.decoder))
    assert backends.dubbing.runtime_commitment() == run.worker.measure_runtime
    reason = _not_verified(verify(run, auditor_for(run, tmp_path, backends)))
    assert "its own machine, not the packet" in reason
