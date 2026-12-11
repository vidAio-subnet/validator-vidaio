"""A stale-pointer HOLD retries soon; other HOLDs and REFUSEs keep the full cadence.

Mainnet 2026-09-06: the thin validator attempted every 72 min, phase-locked ~1 min
after each epoch close, and saw ``pointer=(24967, …), chain=(24968, …)`` before the
finalizer published — two publications in sixteen attempts.
"""
from __future__ import annotations

import asyncio

from vidaio.weightsetter.shared_snapshot import SnapshotDigestMismatch, SnapshotUnavailable


class _Provider:
    def __init__(self, exc: Exception) -> None:
        self.exc, self.calls = exc, 0

    def miner_snapshots(self):
        self.calls += 1
        raise self.exc


def _lagging() -> _Provider:
    return _Provider(SnapshotUnavailable(
        "authority latest pointer is not the archive chain's latest finalized epoch: "
        "pointer=(24967, 9011542), chain=(24968, 9011902)"))


async def test_stale_pointer_hold_retries_on_the_short_cadence(make_setter, mk_miner):
    provider = _lagging()
    setter = make_setter([mk_miner(1)], snapshots_override=provider,
                         attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=0.01)
    attempts = 0
    original = setter.attempt_once

    async def attempt():
        nonlocal attempts
        attempts += 1
        if attempts >= 3:
            setter.request_stop()
        return await original()

    setter.attempt_once = attempt
    await asyncio.wait_for(setter.run(), timeout=5)  # far below one 3600 s cadence
    assert attempts == 3 and provider.calls == 3
    assert setter._next_attempt_delay(0.0) == 0.01


async def test_stale_hold_shortens_only_the_next_wait(make_setter, mk_miner):
    setter = make_setter([mk_miner(1)], snapshots_override=_lagging(),
                         attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=120.0)
    assert await setter.attempt_once() is False
    assert setter._next_attempt_delay(20.0) == 100.0
    setter._hold_retry_soon = False  # what the loop does before every attempt
    assert setter._next_attempt_delay(20.0) == 3580.0
    assert setter._next_attempt_delay(0.0) == 3600.0


async def test_tamper_refuse_keeps_the_full_cadence(make_setter, mk_miner):
    provider = _Provider(SnapshotDigestMismatch("someone tampered"))
    setter = make_setter([mk_miner(1)], snapshots_override=provider,
                         attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=0.01)
    setter._hold_retry_soon = False
    assert await setter.attempt_once() is False
    assert setter._next_attempt_delay(0.0) == 3600.0


# -- a stale chain view: the node's own head is old, whatever this process last read ---

import logging

import pytest

from weightsetter_support import LostResponseChain, _ChainProxy, _VectorReadable

from datetime import timedelta

from vidaio.chain import (
    ChainStateUnavailable,
    ChainView,
    ChainViewStale,
    SetWeightsResult,
    SubmittedWeights,
)
from vidaio.chain.signing_guard import STALE_CHAIN_VIEW_PREFIX
from vidaio.weightsetter import intents

_NOW = 1_800_000_000.0


def _view(*, best_age: float = 6.0) -> ChainView:
    return ChainView(
        best_hash="0x" + "a" * 64, best_block=9_012_345, best_time=_NOW - best_age,
        finalized_hash="0x" + "f" * 64, finalized_block=9_012_342,
        finalized_time=_NOW - best_age - 36.0, observed_at=_NOW,
    )


def _stale() -> ChainViewStale:
    return ChainViewStale(
        "best_head_stale",
        "best head 9011745 is 7212.0s old (limit 60s)",
        {"best_block": 9011745, "best_head_age_seconds": 7212.0,
         "finalized_block": 9011742, "finalized_head_age_seconds": 7248.0},
    )


class DatedChain(_ChainProxy, _VectorReadable):
    """An adapter that can date its heads; `view` is what the next check answers."""

    def __init__(self, inner, view=None) -> None:
        super().__init__(inner)
        self.view = view if view is not None else _view()
        self.checks = 0
        self.writes = 0

    def require_fresh_chain_view(self):
        self.checks += 1
        if isinstance(self.view, BaseException):
            raise self.view
        return self.view

    async def set_weights(self, weights, *, version_key, hotkeys=None):
        self.writes += 1
        return await super().set_weights(weights, version_key=version_key, hotkeys=hotkeys)


def _skips(setter, reason: str) -> float:
    return setter.metric_chain_state_skips.labels(reason=reason)._value.get()


async def test_stale_chain_view_holds_before_anything_is_composed_and_retries_soon(
    make_setter, chain, conn, mk_miner, caplog,
):
    remote = DatedChain(chain, _stale())
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=120.0,
                         publication_enabled=False)
    with caplog.at_level(logging.ERROR, logger="weight-setter"):
        assert await setter.attempt_once() is False
    assert remote.writes == 0 and intents.intents(conn) == []
    assert _skips(setter, "chain_view_stale") == 1
    assert setter._next_attempt_delay(20.0) == 100.0  # not a full cadence away
    assert setter.metric_best_head_age._value.get() == 7212.0
    assert setter.metric_finalized_head_age._value.get() == 7248.0
    [record] = [r for r in caplog.records if "chain view is stale" in r.getMessage()]
    assert record.levelno == logging.ERROR
    assert record.fields["reason"] == "best_head_stale"
    assert record.fields["best_block"] == 9011745
    assert "7212.0s old (limit 60s)" in record.fields["error"]

    # The next check passes: the hold ends by itself and the vector is submitted.
    remote.view = _view()
    setter._hold_retry_soon = False
    assert await setter.attempt_once() is True
    assert remote.writes == 1
    assert setter.metric_best_head_age._value.get() == 6.0
    assert setter._next_attempt_delay(0.0) == 3600.0


async def test_undated_head_holds_too(make_setter, chain, conn, mk_miner):
    remote = DatedChain(chain, ChainStateUnavailable("cannot read a dated chain view"))
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=120.0)
    assert await setter.attempt_once() is False
    assert remote.writes == 0 and intents.intents(conn) == []
    assert _skips(setter, "chain_view_unavailable") == 1
    assert setter._next_attempt_delay(0.0) == 120.0


async def test_stale_view_hold_does_not_depend_on_the_snapshot_age_gate(
    make_setter, chain, mk_miner,
):
    remote = DatedChain(chain, _stale())
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         max_chain_snapshot_age_seconds=0)
    assert await setter.attempt_once() is False
    assert remote.writes == 0


async def test_adapter_that_cannot_date_its_heads_is_unaffected(make_setter, mk_miner):
    setter = make_setter([mk_miner(1)], publication_enabled=False)
    assert await setter.attempt_once() is True
    assert setter._chain_view_hold is None


class RefusingSigner(DatedChain):
    """The view check passes, then the signer refuses at set_weights."""

    def __init__(self, inner, *, raises: bool) -> None:
        super().__init__(inner)
        self.raises = raises
        self.refuse = True

    async def set_weights(self, weights, *, version_key, hotkeys=None):
        if not self.refuse:
            return await super().set_weights(weights, version_key=version_key, hotkeys=hotkeys)
        self.writes += 1
        if self.raises:
            raise _stale()
        return SetWeightsResult(
            success=False, block=self.inner.current_block(),
            message=f"{STALE_CHAIN_VIEW_PREFIX} {_stale()}",
        )


@pytest.mark.parametrize("raises", [False, True])
async def test_signer_refusal_is_settled_as_a_no_write_and_never_left_pending(
    make_setter, chain, conn, mk_miner, raises,
):
    remote = RefusingSigner(chain, raises=raises)
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=120.0,
                         publication_enabled=False)
    assert await setter.attempt_once() is False
    # One write, no retry loop: a refusal is not an ambiguous attempt.
    assert remote.writes == 1
    [row] = intents.intents(conn)
    assert row["state"] == intents.STATE_ABANDONED
    assert row["resolution"] == "stale_chain_view"
    # Nothing pending, so nothing can later be relabelled as an unrevealed
    # commitment and hold every attempt.
    assert intents.unsettled_intents(conn) == [] and intents.pending_reveals(conn) == []
    assert setter.metric_unresolved_intents._value.get() == 0
    assert setter.metric_stale_view_refusals.labels(write="set_weights")._value.get() == 1
    assert setter.metric_chain_failures._value.get() == 0
    assert setter._next_attempt_delay(20.0) == 100.0

    # The retry writes a NEW intent and lands; the refused one stays abandoned.
    remote.refuse = False
    setter._hold_retry_soon = False
    assert await setter.attempt_once() is True
    refused, landed = intents.intents(conn)
    assert refused["state"] == intents.STATE_ABANDONED
    assert landed["resolution"] == "chain_accepted"
    assert len(chain.weight_calls) == 1


async def test_refusal_of_a_retry_says_nothing_about_an_earlier_ambiguous_write(
    make_setter, chain, conn, mk_miner,
):
    class LostThenRefused(LostResponseChain):
        """The first write lands but its response is lost; the retry is refused."""

        async def set_weights(self, weights, *, version_key, hotkeys=None):
            if self.calls >= 1:
                self.calls += 1
                return SetWeightsResult(
                    success=False, block=self.inner.current_block(),
                    message=f"{STALE_CHAIN_VIEW_PREFIX} {_stale()}",
                )
            return await super().set_weights(weights, version_key=version_key, hotkeys=hotkeys)

    remote = LostThenRefused(chain)
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         publication_enabled=False)
    assert await setter.attempt_once() is False
    [row] = intents.intents(conn)
    # The first write may be live on chain: the refusal must not bury it.
    assert row["state"] == intents.STATE_PENDING
    assert row["resolution"] is None


async def test_stale_view_never_becomes_a_verdict_on_a_pending_intent(
    make_setter, chain, conn, mk_miner, clock,
):
    remote = DatedChain(chain)
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         publication_enabled=False)
    intent_id = intents.record_intent(
        conn, created_at=setter._iso_now(), attempt_block=1, version_key=16,
        weights={1: 1.0}, packet_digests=[],
    )
    clock.advance(100_000)
    remote.view = _stale()
    for _ in range(3):
        assert await setter.reconcile() == 0
        assert intents.get_intent(conn, intent_id)["state"] == intents.STATE_PENDING
    # With a current view the same read is a positive denial (no weight record).
    remote.view = _view()
    assert await setter.reconcile() == 1
    assert intents.get_intent(conn, intent_id)["state"] == intents.STATE_ABANDONED


# -- a pool rejection that depends on which node judged the extrinsic ------------------


class RejectingPool(DatedChain):
    """The node answers the write with a definite pool rejection."""

    def __init__(self, inner, message: str) -> None:
        super().__init__(inner)
        self.message = message

    async def set_weights(self, weights, *, version_key, hotkeys=None):
        self.writes += 1
        return SetWeightsResult(
            success=False, block=self.inner.current_block(), message=self.message
        )


@pytest.mark.parametrize(
    "message,retry_soon",
    [
        ("pool_rejection: stale_nonce: Invalid Transaction: Transaction is outdated", True),
        ("pool_rejection: bad_proof: Invalid Transaction: Transaction has a bad signature", True),
        # The settled verdict after a "banned" answer: in its present wording, and
        # with the node's own words in it. "temporarily" holds the letters of
        # "tempo"; read as the tempo gate, this was settled at INFO as tempo_gated
        # with no retry for a whole cadence.
        ("pool_rejection: nonce_taken: pool answer 1012 (banned): the signed extrinsic is in"
         " none of the finalized blocks 99..105 and the account nonce has passed 7: the nonce"
         " was taken by another extrinsic", True),
        ("pool_rejection: nonce_taken: Transaction is temporarily banned (1012): the nonce was"
         " taken by another extrinsic", True),
        ("Invalid Transaction: Inability to pay some fees", False),
    ],
)
async def test_view_dependent_pool_rejection_is_settled_and_retried_soon(
    make_setter, chain, conn, mk_miner, message, retry_soon,
):
    remote = RejectingPool(chain, message)
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=120.0)
    assert await setter.attempt_once() is False
    [row] = intents.intents(conn)
    # A definite rejection either way: settled at once, as before.
    assert remote.writes == 1
    assert row["state"] == intents.STATE_ABANDONED and row["resolution"] == "chain_rejected"
    assert setter.metric_chain_failures._value.get() == 1
    assert setter.metric_tempo_gated._value.get() == 0
    assert setter._next_attempt_delay(0.0) == (120.0 if retry_soon else 3600.0)


async def test_tempo_gate_is_still_a_reschedule_and_not_a_failure(
    make_setter, chain, conn, mk_miner,
):
    remote = RejectingPool(chain, "tempo gate: rate-limit window open (3/100 blocks)")
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=120.0)
    assert await setter.attempt_once() is False
    [row] = intents.intents(conn)
    assert row["resolution"] == "tempo_gated"
    assert setter.metric_tempo_gated._value.get() == 1
    assert setter.metric_chain_failures._value.get() == 0


async def test_endpoint_in_use_is_a_gauge_by_lane(make_setter, chain, mk_miner):
    class Rotated(DatedChain):
        def endpoint_status(self):
            return {"main": {"endpoint": "wss://archive.example.net:443", "index": 1},
                    "anchor": {"endpoint": "wss://rpc.example.org:443", "index": 0}}

    setter = make_setter([mk_miner(1)], chain_override=Rotated(chain),
                         validator_hotkey="validator", publication_enabled=False)
    await setter.attempt_once()
    gauge = setter.metric_chain_endpoint_index
    assert gauge.labels(lane="main")._value.get() == 1
    assert gauge.labels(lane="anchor")._value.get() == 0


# -- dating an attempt, and a read, against a verified head ---------------------------


async def test_attempt_block_is_never_below_the_verified_best_head(
    make_setter, chain, conn, mk_miner,
):
    # The snapshot head is an unpinned read; a node behind the chain can answer it
    # even when the dated view just passed. The intent is dated from the higher one.
    remote = DatedChain(chain)  # verified best head 9_012_345; snapshot head 1
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         publication_enabled=False)
    assert await setter.attempt_once() is True
    assert intents.intents(conn)[0]["attempt_block"] == 9_012_345


async def test_old_dated_read_cannot_deny_a_pending_intent(
    make_setter, chain, conn, mk_miner, clock,
):
    class DatedRecord(DatedChain):
        proof_age = 20.0

        def submitted_weights(self, hotkey):
            return SubmittedWeights(
                weights={77: 65535.0}, block=0, finalized_block=5000,
                finalized_time=clock() - timedelta(seconds=self.proof_age),
            )

    remote = DatedRecord(chain)
    setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                         publication_enabled=False)
    intent_id = intents.record_intent(
        conn, created_at=setter._iso_now(), attempt_block=10, version_key=16,
        weights={1: 1.0}, packet_digests=[],
    )
    clock.advance(100_000)
    remote.proof_age = 7200.0  # a node two hours behind shows the pre-write record
    for _ in range(3):
        assert await setter.reconcile() == 0
        row = intents.get_intent(conn, intent_id)
        assert row["state"] == intents.STATE_PENDING and row["last_check"] == "unknown"
    remote.proof_age = 20.0  # the same record from a current node is a denial
    assert await setter.reconcile() == 1
    assert intents.get_intent(conn, intent_id)["state"] == intents.STATE_ABANDONED


async def test_write_that_failed_before_signing_has_its_own_name(
    make_setter, chain, conn, mk_miner,
):
    from vidaio.chain.signing_guard import NO_WRITE_PREFIX, NothingSigned

    class FailsBeforeSigning(DatedChain):
        raises = False

        async def set_weights(self, weights, *, version_key, hotkeys=None):
            self.writes += 1
            failure = NothingSigned(
                "failed_before_signing", "the write failed before any extrinsic was "
                "signed, so nothing was sent: OSError: socket closed")
            if self.raises:
                raise failure
            return SetWeightsResult(success=False, block=1, message=f"{NO_WRITE_PREFIX} {failure}")

    for raises in (False, True):
        remote = FailsBeforeSigning(chain)
        remote.raises = raises
        setter = make_setter([mk_miner(1)], chain_override=remote, validator_hotkey="validator",
                             attempt_interval_seconds=3600.0, stale_snapshot_retry_seconds=120.0)
        assert await setter.attempt_once() is False
        row = intents.intents(conn)[-1]
        # Settled at once like a refusal, retried soon, but not called a stale view.
        assert (row["state"], row["resolution"]) == (
            intents.STATE_ABANDONED, "no_write_before_signing")
        assert remote.writes == 1 and setter._next_attempt_delay(0.0) == 120.0
