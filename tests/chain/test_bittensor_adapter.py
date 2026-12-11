"""Fake-transport unit tests for the REAL bittensor ChainAdapter.

Every logic path of vidaio/chain/bittensor_adapter.py is exercised against a FAKE
transport — no live chain, no heavy bittensor dep. The real transport (the only
part that imports bittensor) is validated on testnet, not here; these tests prove
the ADAPTER's decisions: u16 quantization determinism, metagraph->ChainNeuron
mapping, set_weights classification, submitted-weights readback + commit-reveal
awareness, freshness, hotkey->uid reconciliation, and the reconnect discipline.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections import deque
import threading
import types
from datetime import datetime, timezone

import pytest

from vidaio.chain import (
    BittensorAdapterConfig,
    BittensorChainAdapter,
    BittensorHotkeySigner,
    BittensorReadOnlyChainAdapter,
    ChainStateUnavailable,
    PendingWeightReveal,
    CommitmentRecordReadable,
    EpochBoundary,
    HistoricalEpochAnchorReadable,
    SubmittedWeights,
    make_chain_adapter,
    make_read_only_chain_adapter,
    quantize_u16,
)
from vidaio.chain.adapter import is_tempo_gate_message
from vidaio.chain.bittensor_adapter import (
    AuthorityAnchorConfirmationPending,
    AuthorityAnchorExpiredAbsent,
    AuthorityAnchorRejected,
    ChainReadTimeout,
    EpochScheduleView,
    MetagraphView,
    ReadOnlyChainError,
    U16_MAX,
    _CommitmentUsageView,
    _RealSubtensorTransport,
    _classify_pool_rejection,
    _hotkey_in_timelocked_commits,
    _is_ambiguous_transport_error,
    _parse_chain_result,
)
from vidaio.chain.signing_guard import (
    POOL_REJECTION_PREFIX,
    STALE_CHAIN_VIEW_PREFIX,
    ChainView,
    ChainViewStale,
    NO_WRITE_PREFIX,
    NonceViewIncoherent,
    NothingSigned,
    install_signing_guards,
)
from vidaio.audit import NotConfiguredError
from vidaio.tokenomics.quantize import max_normalize_u16
from vidaio.weightsetter.intents import quantize_weights, weights_match


# --------------------------------------------------------------------------------------
# v10 SDK result shapes (ExtrinsicResponse + its receipt)
# --------------------------------------------------------------------------------------


class FakeReceipt:
    """A stand-in for a v10 ExtrinsicReceipt — carries the extrinsic hash."""

    def __init__(self, extrinsic_hash: str) -> None:
        self.extrinsic_hash = extrinsic_hash


class FakeExtrinsicResponse:
    """A stand-in for bittensor v10 `ExtrinsicResponse` (duck-typed by `.success`).

    Crucially it is TRUTHY even for a rejection (mirrors the real object), so a
    `bool(response)` classifier would read a failure as a success.
    """

    def __init__(
        self,
        success: bool,
        message: str = "",
        receipt=None,
        error: BaseException | dict | None = None,
    ) -> None:
        self.success = success
        self.message = message
        self.extrinsic_receipt = receipt
        self.error = error

    def __bool__(self) -> bool:  # a rejection object can still be truthy
        return True


# --------------------------------------------------------------------------------------
# Fake transport
# --------------------------------------------------------------------------------------


class FakeTransport:
    """A programmable stand-in for _SubtensorTransport — records + can raise."""

    def __init__(
        self,
        *,
        view: MetagraphView | None = None,
        uid_map: dict[str, int] | None = None,
        subnet_owner_hotkey: str | None = None,
        weights: dict[int, list[tuple[int, int]]] | None = None,
        last_update: dict[int, int] | None = None,
        timelocked_commits: dict[int, list[str]] | None = None,
        epoch: int = 0,
        commit_reveal: bool = False,
        rate_limit: int = 0,
        block: int = 1000,
        finalized_block: int | None = None,
        epoch_closes: dict[int, int] | None = None,
        set_result=(True, "included"),
        store_successful_non_cr_write: bool = True,
        commit_result=(True, "0xdeadbeef"),
        commitment_history: dict[int, tuple[str, int] | None] | None = None,
        commitment_max_space: int = 3100,
        commitment_usage_epoch: int | None = None,
        commitment_used_space: int = 0,
    ) -> None:
        self._view = view
        self._uid_map = uid_map or {}
        self._subnet_owner_hotkey = subnet_owner_hotkey
        self._weights = weights or {}
        self._last_update = last_update or {}
        #: v10 timelocked commits, keyed by (implicit netuid) EPOCH -> [hotkeys
        #: with a commit pending reveal].
        self._timelocked_commits = timelocked_commits or {}
        self._epoch = epoch
        self._commit_reveal = commit_reveal
        self._rate_limit = rate_limit
        self._block = block
        self._finalized_block = block if finalized_block is None else finalized_block
        self._epoch_closes = dict(epoch_closes or {})
        # A raw SDK result: a legacy (bool, msg) tuple, a bare bool, a v10
        # FakeExtrinsicResponse, or an exception instance (raised). Runs through the
        # real `_parse_chain_result`, exactly like the production transport.
        self.set_result = set_result
        self.store_successful_non_cr_write = store_successful_non_cr_write
        self.commit_result = commit_result
        self.commitment_history = commitment_history or {}
        self._commitment_max_space = commitment_max_space
        self._commitment_usage_epoch = commitment_usage_epoch
        self._commitment_used_space = commitment_used_space
        self.metagraph_calls: list[tuple[int, int | None]] = []
        self.set_calls: list[tuple[list[int], list[int], int]] = []
        self.submitted_weights_calls = 0
        #: v10.5.0 set_commitment(data: str) — the payload crosses this seam as a
        #: STR, never bytes. Records exactly what the adapter passed.
        self.commit_calls: list[str] = []
        #: the last-committed payload, served back by get_commitment as ascii bytes
        #: (parse_anchor_digest decodes ascii) so the anchor round-trips: str in ->
        #: str out -> the same digest.
        self._committed: str | None = None
        #: the block the last commitment landed at (an internal review — the beacon binds
        #: to it). Recorded by set_commitment as the then-current block.
        self._commit_block: int | None = None
        self.commitment_read_calls: list[tuple[str, int | None]] = []
        self.commitment_usage_calls: list[tuple[int, str, int]] = []
        self.closed = 0
        self.raise_on: set[str] = set()
        self.raise_exc: BaseException = RuntimeError("transport boom")

    def _maybe(self, name: str) -> None:
        if name in self.raise_on:
            raise self.raise_exc

    def current_block(self) -> int:
        self._maybe("current_block")
        return self._block

    def finalized_block(self) -> int:
        self._maybe("finalized_block")
        return self._finalized_block

    def epoch_index(self, netuid: int, block_number: int) -> int:
        self._maybe("epoch_index")
        return max(
            (
                epoch
                for epoch, close in self._epoch_closes.items()
                if close <= block_number
            ),
            default=0,
        )

    def epoch_schedule(self, netuid: int, block_number: int) -> EpochScheduleView:
        self._maybe("epoch_schedule")
        index = self.epoch_index(netuid, block_number)
        last = self._epoch_closes.get(index, 0)
        return EpochScheduleView(
            block=block_number,
            last_epoch_block=last,
            pending_epoch_at=0,
            subnet_epoch_index=index,
            tempo=100,
            blocks_since_last_step=max(0, block_number - last),
        )

    def metagraph(self, netuid: int, block_number: int | None = None) -> MetagraphView:
        self._maybe("metagraph")
        self.metagraph_calls.append((netuid, block_number))
        assert self._view is not None
        if block_number is None:
            return self._view
        return MetagraphView(
            block=block_number,
            hotkeys=self._view.hotkeys,
            coldkeys=self._view.coldkeys,
            axon_ips=self._view.axon_ips,
            alpha_stake=self._view.alpha_stake,
            emission=self._view.emission,
            validator_permit=self._view.validator_permit,
            last_update=self._view.last_update,
            registration_block=self._view.registration_block,
            axon_ports=self._view.axon_ports,
        )

    def set_weights(self, *, netuid, uids, weights, version_key):
        self.set_calls.append((list(uids), list(weights), version_key))
        if isinstance(self.set_result, BaseException):
            raise self.set_result
        outcome = _parse_chain_result(self.set_result)  # the real classifier
        if (
            outcome.success
            and not self._commit_reveal
            and self.store_successful_non_cr_write
        ):
            source_uid = next(
                (
                    uid
                    for uid, permitted in enumerate(self._view.validator_permit)
                    if permitted
                ),
                None,
            )
            if source_uid is not None:
                emitted = max_normalize_u16(dict(zip(uids, weights, strict=True)))
                self._weights[source_uid] = list(emitted.items())
                self._last_update[source_uid] = (
                    max(self._block, int(self._view.block)) + 1
                )
        return outcome.success, outcome.message, self._commit_reveal

    def commit_reveal_enabled(self, netuid):
        self._maybe("commit_reveal_enabled")
        return self._commit_reveal

    def query_weights(self, netuid, uid):
        self._maybe("query_weights")
        return self._weights.get(uid, [])

    def query_last_update(self, netuid, uid):
        self._maybe("query_last_update")
        return self._last_update.get(uid, 0)

    def submitted_weights_at_finalized_head(self, netuid, hotkey):
        self.submitted_weights_calls += 1
        self._maybe("submitted_weights_at_finalized_head")
        if self.pending_timelocked_commit(netuid, hotkey):
            raise PendingWeightReveal("weight commit pending reveal")
        self._maybe("query_weights")
        self._maybe("query_last_update")
        uid = self._uid_map.get(hotkey)
        if uid is None:
            raise LookupError(f"unregistered hotkey {hotkey}")
        raw = self._weights.get(uid, [])
        if not raw:
            return None
        return SubmittedWeights(
            weights={int(target): float(weight) for target, weight in raw},
            block=int(self._last_update.get(uid, 0)),
        )

    def pending_timelocked_commit(self, netuid, hotkey):
        self._maybe("pending_timelocked_commit")
        return hotkey in self._timelocked_commits.get(self._epoch, [])

    def uid_for_hotkey(self, hotkey, netuid):
        self._maybe("uid_for_hotkey")
        return self._uid_map.get(hotkey)

    def subnet_owner_hotkey(self, netuid):
        self._maybe("subnet_owner_hotkey")
        return self._subnet_owner_hotkey

    def weights_rate_limit(self, netuid):
        self._maybe("weights_rate_limit")
        return self._rate_limit

    def commitment_rate_limit(self):
        self._maybe("commitment_rate_limit")
        return 7

    def commitment_usage(self, *, netuid, ss58, block_number):
        self._maybe("commitment_usage")
        self.commitment_usage_calls.append((netuid, ss58, block_number))
        return _CommitmentUsageView(
            block=block_number,
            max_space=self._commitment_max_space,
            usage_epoch=self._commitment_usage_epoch,
            used_space=self._commitment_used_space,
        )

    def tempo(self, netuid):
        return 100

    def block_time(self, block_number):
        self._maybe("block_time")
        if block_number > self._block:
            return None
        return datetime.fromtimestamp(block_number * 12, tz=timezone.utc)

    def set_commitment(self, *, netuid, payload):
        # v10.5.0 set_commitment(data: str) does data.encode() itself: the real SDK
        # RAISES on bytes. Model that strictly so a regression that hands bytes to
        # the transport is caught here rather than mid-extrinsic.
        if not isinstance(payload, str):
            raise TypeError(
                f"set_commitment(data) must be str, got {type(payload).__name__}"
            )
        self.commit_calls.append(payload)
        self._committed = payload
        self._commit_block = self._block  # the inclusion block
        if isinstance(self.commit_result, BaseException):
            raise self.commit_result
        outcome = _parse_chain_result(self.commit_result)
        if not outcome.success:
            raise OSError(f"set_commitment rejected: {outcome.message}")
        return outcome.receipt_hash or outcome.message or "committed"

    def get_commitment(self, *, netuid, ss58, block_number=None):
        self._maybe("get_commitment")
        self.commitment_read_calls.append(("payload", block_number))
        if block_number is not None:
            record = self.commitment_history.get(block_number)
            return None if record is None else record[0].encode("ascii")
        if self._committed is None:
            return None
        # The chain stores/returns the ascii payload bytes (parse_anchor_digest
        # decodes ascii) — mirrors _RealSubtensorTransport.get_commitment.
        return self._committed.encode("ascii")

    def get_commitment_block(self, *, netuid, ss58, block_number=None):
        self._maybe("get_commitment_block")
        self.commitment_read_calls.append(("block", block_number))
        if block_number is not None:
            record = self.commitment_history.get(block_number)
            return None if record is None else record[1]
        return self._commit_block  # None until something is committed

    def get_block_hash(self, block_number):
        self._maybe("get_block_hash")
        # A deterministic 0x-prefixed hash of the block height (the real substrate hash
        # is 0x-prefixed too; the adapter strips 0x before returning the beacon).
        return "0x" + f"{block_number:064x}"

    def close(self):
        self.closed += 1


def make_view(n: int = 3, *, own: int = 0) -> MetagraphView:
    """A metagraph with uid `own` as the validator and the rest as miners."""
    return MetagraphView(
        block=1000,
        hotkeys=[f"hk-{i}" for i in range(n)],
        coldkeys=[f"ck-{i}" for i in range(n)],
        axon_ips=[f"10.0.0.{i}" for i in range(n)],
        alpha_stake=[100.0 * i for i in range(n)],
        emission=[0.5 * i for i in range(n)],
        validator_permit=[i == own for i in range(n)],
        last_update=[900 + i for i in range(n)],
        registration_block=[800 + i for i in range(n)],
        axon_ports=[8300 + i for i in range(n)],
    )


def make_adapter(transport: FakeTransport, **cfg_overrides) -> BittensorChainAdapter:
    cfg = BittensorAdapterConfig(
        validator_hotkey=cfg_overrides.pop("validator_hotkey", "hk-0"),
        netuid=1,
        metagraph_ttl_seconds=cfg_overrides.pop("metagraph_ttl_seconds", 120.0),
        reconnect_after_consecutive_failures=cfg_overrides.pop("reconnect_after", 3),
        # Keep proof-exhaustion tests instant. Production/default-contract tests
        # below independently pin the real one-block delay.
        weight_readback_delay_seconds=cfg_overrides.pop(
            "weight_readback_delay_seconds", 0.0
        ),
        **cfg_overrides,
    )
    return BittensorChainAdapter(cfg, transport=transport)


def test_best_head_read_is_fresh_and_does_not_substitute_cached_or_finalized():
    transport = FakeTransport(block=120, finalized_block=110)
    adapter = make_adapter(transport)
    adapter._block = 90
    assert adapter.best_head_block() == 120
    transport._block = 121
    assert adapter.best_head_block() == 121
    assert adapter.current_block() == 90
    assert adapter.finalized_block() == 110


@pytest.mark.parametrize("bad", [True, -1, 1.5, "120"])
def test_best_head_read_refuses_invalid_height_without_cache_fallback(bad):
    transport = FakeTransport()
    transport.current_block = lambda: bad
    adapter = make_adapter(transport)
    adapter._block = 100
    with pytest.raises(ChainStateUnavailable):
        adapter.best_head_block()


def test_best_head_read_deadline_includes_transport_lock_contention():
    import time
    adapter = make_adapter(FakeTransport(), rpc_timeout_seconds=.05)
    generation = adapter._main_generation
    generation.lock.acquire()
    started = time.monotonic()
    try:
        with pytest.raises(ChainStateUnavailable):
            adapter.best_head_block()
        assert time.monotonic() - started < .5
    finally:
        generation.lock.release()


@pytest.mark.parametrize(
    ("method", "call"),
    [
        ("current_block", lambda a: a.best_head_block()),
        ("finalized_block", lambda a: a.finalized_block()),
        ("epoch_index", lambda a: a._epoch_index_at(1, 350)),
        ("epoch_schedule", lambda a: a._epoch_schedule_at(1, 350)),
        ("block_time", lambda a: a.block_time(333)),
        ("subnet_owner_hotkey", lambda a: a.get_burn_uid()),
        ("metagraph", lambda a: a.neurons_at(333)),
        ("metagraph", lambda a: a.refresh_for_authority_finalizer()),
        ("current_block", lambda a: a.commitment_capacity(1, "hk-0")),
    ],
)
def test_finalizer_chain_read_timeout_reconnects_next_read(monkeypatch, method, call):
    import time
    import vidaio.chain.bittensor_adapter as module

    monkeypatch.setattr(module, "_CHAIN_ARCHIVE_READ_SECONDS", .05)
    release = threading.Event()
    exited = threading.Event()
    old = FakeTransport(view=make_view(), block=350)
    original = getattr(old, method)

    def blocked(*args, **kwargs):
        try:
            assert release.wait(2)
            return original(*args, **kwargs)
        finally:
            exited.set()

    setattr(old, method, blocked)
    fresh = FakeTransport(
        view=make_view(), block=350, uid_map={"hk-0": 0},
        subnet_owner_hotkey="hk-0", epoch_closes={41: 310, 42: 333},
    )
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, rpc_timeout_seconds=.05),
        transport=old, connect_transport=lambda: fresh,
    )
    started = time.monotonic()
    try:
        with pytest.raises(ChainReadTimeout) as error:
            call(adapter)
        assert isinstance(error.value, (ChainStateUnavailable, TimeoutError))
        assert time.monotonic() - started < .5
        assert adapter._condemned
        # A fresh generation serves retry while the old SDK call is still busy.
        call(adapter)
        assert adapter._main_generation.transport is fresh
        assert not adapter._condemned
    finally:
        release.set()
        assert exited.wait(1)


def test_expired_lock_waiter_never_reads_the_replacement():
    class CountingTransport(FakeTransport):
        calls = 0

        def current_block(self):
            self.calls += 1
            return super().current_block()

    old = CountingTransport()
    fresh = CountingTransport()
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", rpc_timeout_seconds=.05),
        transport=old, connect_transport=lambda: fresh,
    )
    generation = adapter._main_generation
    generation.lock.acquire()
    try:
        with pytest.raises(ChainReadTimeout):
            adapter.best_head_block()
        assert adapter.best_head_block() == fresh._block
    finally:
        generation.lock.release()
    # Joining read workers proves the timed-out waiter cannot wake later and
    # consume the fresh socket after the caller already received its HOLD.
    for thread in threading.enumerate():
        if thread.name == "bt-rpc-best_head_block":
            thread.join(1)
            assert not thread.is_alive()
    assert old.calls == 0
    assert fresh.calls == 1


def test_refresh_timeout_keeps_snapshot_and_cannot_publish_late_result():
    clock = [1000.0]
    old = FakeTransport(view=make_view(2), block=1000)
    fresh = FakeTransport(view=make_view(3), block=2000)
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", rpc_timeout_seconds=.05),
        transport=old, connect_transport=lambda: fresh, clock=lambda: clock[0],
    )
    adapter.refresh()
    clock[0] += 200
    release = threading.Event()
    original = old.metagraph

    def blocked(*args, **kwargs):
        assert release.wait(2)
        return original(*args, **kwargs)

    old.metagraph = blocked
    try:
        adapter.refresh()  # The ordinary refresh contract still never raises.
        assert adapter.current_block() == 1000
        assert len(adapter.neurons()) == 2
        assert "ChainReadTimeout" in adapter.last_refresh_error
        adapter.refresh_for_authority_finalizer()
        assert adapter.current_block() == 2000
    finally:
        release.set()
    for thread in threading.enumerate():
        if thread.name == "bt-rpc-_read_refresh_snapshot":
            thread.join(1)
            assert not thread.is_alive()
    assert adapter.current_block() == 2000
    assert len(adapter.neurons()) == 3
    assert adapter.last_refresh_error is None


def test_optional_refresh_rate_limit_does_not_swallow_timeout():
    transport = FakeTransport(view=make_view())
    transport.raise_on = {"weights_rate_limit"}
    transport.raise_exc = TimeoutError("slow optional storage")
    adapter = make_adapter(transport)
    with pytest.raises(ChainReadTimeout):
        adapter.refresh_for_authority_finalizer()
    assert adapter.last_successful_refresh is None
    assert adapter._condemned


def test_epoch_search_timeout_is_not_treated_as_migration_absence():
    class Archive(FakeTransport):
        calls = []

        def epoch_index(self, netuid, block_number):
            self.calls.append(block_number)
            raise TimeoutError("archive endpoint stalled")

    transport = Archive()
    adapter = make_adapter(transport)
    with pytest.raises(ChainReadTimeout):
        adapter._find_epoch_close_block(
            netuid=1, epoch_id=42, finalized=350, finalized_index=42,
        )
    assert transport.calls == [349]
    assert not adapter._epoch_boundaries


def test_epoch_migration_prefix_probe_timeout_propagates_immediately():
    class Archive(FakeTransport):
        calls = []

        def epoch_index(self, netuid, block_number):
            self.calls.append(block_number)
            if block_number >= 348:
                return 42
            if block_number == 346:
                raise LookupError("pre-migration block")
            raise TimeoutError("slow prefix probe")

    transport = Archive()
    adapter = make_adapter(transport)
    with pytest.raises(ChainReadTimeout):
        adapter._find_epoch_close_block(
            netuid=1, epoch_id=42, finalized=350, finalized_index=42,
        )
    assert transport.calls == [349, 348, 346, 347]
    assert not adapter._epoch_boundaries


def test_epoch_search_has_one_aggregate_deadline_and_no_late_cache(monkeypatch):
    import time
    import vidaio.chain.bittensor_adapter as module

    monkeypatch.setattr(module, "_CHAIN_ARCHIVE_READ_SECONDS", .06)
    release = threading.Event()

    class SlowArchive(FakeTransport):
        calls = []

        def epoch_index(self, netuid, block_number):
            self.calls.append(block_number)
            if len(self.calls) <= 2:
                time.sleep(.02)  # Individually below the short-read deadline.
                return 42
            assert release.wait(2)
            return super().epoch_index(netuid, block_number)

    old = SlowArchive(epoch_closes={41: 310, 42: 333})
    fresh = FakeTransport(epoch_closes={41: 310, 42: 333})
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, rpc_timeout_seconds=.2),
        transport=old, connect_transport=lambda: fresh,
    )
    started = time.monotonic()
    try:
        with pytest.raises(ChainReadTimeout):
            adapter._find_epoch_close_block(
                netuid=1, epoch_id=42, finalized=350, finalized_index=42,
            )
        assert time.monotonic() - started < .3
        assert adapter._condemned
        assert not adapter._epoch_boundaries
    finally:
        release.set()
    for thread in threading.enumerate():
        if thread.name in {"bt-rpc-_find_epoch_close_block_uncached", "bt-rpc-_epoch_index_at"}:
            thread.join(1)
            assert not thread.is_alive()
    assert old.calls == [349, 348, 346]
    assert not adapter._epoch_boundaries
    assert adapter._find_epoch_close_block(
        netuid=1, epoch_id=42, finalized=350, finalized_index=42,
    ) == 333


def test_reconnect_replacement_returned_after_deadline_is_not_installed():
    release = threading.Event()
    old = FakeTransport()
    late = FakeTransport(block=2000)
    fresh = FakeTransport(block=3000)
    connects = []

    def connect():
        connects.append(None)
        if len(connects) == 1:
            assert release.wait(2)
            return late
        return fresh

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", rpc_timeout_seconds=.05),
        transport=old, connect_transport=connect,
    )
    adapter._condemned = True
    try:
        with pytest.raises(ChainReadTimeout):
            adapter.best_head_block()
        assert adapter._main_generation.transport is old
    finally:
        release.set()
    for thread in threading.enumerate():
        if thread.name == "bt-rpc-best_head_block":
            thread.join(1)
            assert not thread.is_alive()
    assert late.closed == 1
    assert adapter._main_generation.transport is old
    assert adapter.best_head_block() == 3000


def test_reconnect_identity_finishing_after_deadline_discards_replacement():
    release = threading.Event()

    class LateIdentity(FakeTransport):
        def signer_hotkey(self):
            assert release.wait(2)
            return "hk-0"

    old = FakeTransport()
    late = LateIdentity()
    fresh = FakeTransport(block=3000)
    replacements = iter([late, fresh])
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", rpc_timeout_seconds=.05),
        transport=old, connect_transport=lambda: next(replacements),
    )
    adapter._condemned = True
    try:
        with pytest.raises(ChainReadTimeout):
            adapter.best_head_block()
    finally:
        release.set()
    for thread in threading.enumerate():
        if thread.name == "bt-rpc-best_head_block":
            thread.join(1)
            assert not thread.is_alive()
    assert late.closed == 1
    assert adapter._main_generation.transport is old
    assert adapter.best_head_block() == 3000


def test_finalizer_chain_read_budgets_are_30_and_120_seconds(monkeypatch):
    import vidaio.chain.bittensor_adapter as module

    calls = []
    run = module._run_with_timeout

    def recording_run(fn, seconds, name):
        calls.append((name, seconds))
        return run(fn, seconds, name)

    monkeypatch.setattr(module, "_run_with_timeout", recording_run)
    transport = FakeTransport(
        view=make_view(), block=350, uid_map={"hk-0": 0},
        subnet_owner_hotkey="hk-0", epoch_closes={41: 310, 42: 333},
    )
    adapter = make_adapter(transport)
    adapter.refresh_for_authority_finalizer()
    adapter.best_head_block()
    adapter.get_burn_uid()
    adapter.latest_closed_epoch(netuid=1)
    adapter.block_time(333)
    adapter.neurons_at(333)
    expected = {
        "_read_refresh_snapshot": 30,
        "best_head_block": 30,
        "get_burn_uid": 30,
        "finalized_block": 30,
        "_epoch_index_at": 30,
        "_epoch_schedule_at": 30,
        "block_time": 30,
        "neurons_at": 120,
        "_find_epoch_close_block_uncached": 120,
    }
    assert {name for name, _ in calls} == expected.keys()
    for name, seconds in calls:
        assert expected[name] - .5 < seconds <= expected[name]


def test_report_best_head_is_live_bounded_and_failure_never_uses_cache():
    import httpx
    from vidaio.chain.client import HttpChainAdapter
    replies = iter([{"block": 120}, {"block": 121}, {"block": True}])
    timeouts = []
    def handle(request):
        timeouts.append(request.extensions["timeout"])
        assert request.url.path == "/neurons"
        return httpx.Response(200, json=next(replies))
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        adapter = HttpChainAdapter("http://report.invalid", validator_hotkey="test", client=client, timeout_seconds=.2)
        adapter._block = 90
        assert adapter.best_head_block() == 120
        assert adapter.best_head_block() == 121
        assert adapter.current_block() == 90
        with pytest.raises(ChainStateUnavailable):
            adapter.best_head_block()
        assert all(item["read"] == .2 for item in timeouts)


def make_read_only_adapter(
    transport: FakeTransport,
    *,
    connect_transport=None,
    reconnect_after: int = 3,
) -> BittensorReadOnlyChainAdapter:
    return BittensorReadOnlyChainAdapter(
        BittensorAdapterConfig(
            netuid=1,
            validator_hotkey="",
            hotkey_seed_env="",
            read_only=True,
            reconnect_after_consecutive_failures=reconnect_after,
        ),
        transport=transport,
        connect_transport=connect_transport,
    )


@pytest.mark.asyncio
async def test_wallet_free_adapter_reads_metagraph_but_rejects_all_key_operations() -> (
    None
):
    transport = FakeTransport(view=make_view(3))
    # A registration reader must not query a fictitious "own" validator identity.
    transport.raise_on.update({"uid_for_hotkey", "query_last_update"})
    adapter = make_read_only_adapter(transport)

    adapter.refresh()
    assert [neuron.hotkey for neuron in adapter.neurons()] == ["hk-0", "hk-1", "hk-2"]
    assert adapter.own_uid is None
    assert adapter.last_refresh_error is None

    with pytest.raises(ReadOnlyChainError, match="cannot sign"):
        adapter.sign(b"report")
    with pytest.raises(ReadOnlyChainError, match="cannot submit weights"):
        await adapter.set_weights({1: 1.0}, version_key=12)
    with pytest.raises(ReadOnlyChainError, match="cannot anchor"):
        await adapter.anchor_commitment(b"anchor")
    assert transport.set_calls == []
    assert transport.commit_calls == []


def test_wallet_free_adapter_retains_failure_reconnect_discipline() -> None:
    failed = FakeTransport(view=make_view(1))
    failed.raise_on.add("metagraph")
    recovered = FakeTransport(view=make_view(2))
    adapter = make_read_only_adapter(
        failed, connect_transport=lambda: recovered, reconnect_after=1
    )

    adapter.refresh()
    assert adapter.last_refresh_error is not None
    adapter.refresh()

    assert failed.closed == 1
    assert [neuron.hotkey for neuron in adapter.neurons()] == ["hk-0", "hk-1"]
    assert adapter.last_refresh_error is None


def test_burn_uid_is_resolved_from_current_subnet_owner_hotkey() -> None:
    transport = FakeTransport(
        view=make_view(4),
        uid_map={"validator": 0, "owner-current": 3},
        subnet_owner_hotkey="owner-current",
    )
    adapter = make_adapter(transport, validator_hotkey="validator")
    assert adapter.get_burn_uid() == 3


@pytest.mark.parametrize("owner,uid_map", [(None, {}), ("owner-missing", {})])
def test_burn_uid_fails_closed_when_owner_identity_is_unresolvable(
    owner: str | None, uid_map: dict[str, int]
) -> None:
    transport = FakeTransport(
        view=make_view(), uid_map=uid_map, subnet_owner_hotkey=owner
    )
    adapter = make_adapter(transport)
    with pytest.raises(ChainStateUnavailable, match="owner"):
        adapter.get_burn_uid()


def test_burn_uid_chain_read_failure_is_not_replaced_with_uid_zero() -> None:
    transport = FakeTransport(
        view=make_view(), uid_map={"owner": 2}, subnet_owner_hotkey="owner"
    )
    transport.raise_on.add("subnet_owner_hotkey")
    adapter = make_adapter(transport)
    with pytest.raises(ChainStateUnavailable, match="cannot resolve"):
        adapter.get_burn_uid()


# --------------------------------------------------------------------------------------
# quantize_u16 — the convergence-critical function
# --------------------------------------------------------------------------------------


def test_quantize_sums_to_exactly_65535():
    for vec in ({1: 0.5, 2: 0.3, 3: 0.2}, {7: 1.0}, {1: 0.1, 2: 0.1, 3: 0.8}):
        assert sum(quantize_u16(vec).values()) == U16_MAX


def test_quantize_is_deterministic_and_byte_identical_across_validators():
    # Two "validators" holding the SAME float vector (built in DIFFERENT key
    # orders) must emit BYTE-IDENTICAL u16 — the DECISIONS rule-9 property.
    vec_a = {3: 0.2, 1: 0.5, 2: 0.3}
    vec_b = {1: 0.5, 2: 0.3, 3: 0.2}
    q_a = quantize_u16(vec_a)
    q_b = quantize_u16(vec_b)
    assert q_a == q_b
    # identical ordered items (byte-identical serialization)
    assert sorted(q_a.items()) == sorted(q_b.items())
    # and stable across repeated calls
    assert quantize_u16(vec_a) == q_a


def test_quantize_drops_non_positive_and_empty_in_empty_out():
    assert quantize_u16({1: 0.0, 2: -3.0}) == {}
    assert quantize_u16({}) == {}
    q = quantize_u16({1: 1.0, 2: 0.0, 3: -1.0})
    assert set(q) == {1}


def test_quantize_floors_tiny_positive_share_to_at_least_one_unit():
    # A sub-1/65535 share must not vanish to zero (it must stay comparable).
    q = quantize_u16({1: 1e-12, 2: 1.0})
    assert q[1] >= 1
    assert sum(q.values()) == U16_MAX


def test_quantize_refuses_more_positive_miners_than_grid_units():
    with pytest.raises(ValueError):
        quantize_u16({uid: 1.0 for uid in range(U16_MAX + 1)})


def test_quantize_matches_the_weightsetters_grid_for_comparison():
    # The adapter's quantize and the weight-setter's quantize_weights must agree
    # up to the weight-setter's 1-step tolerance, so a submitted vector read back
    # as raw u16 still matches its intent.
    vec = {1: 0.6, 2: 0.4}
    raw_u16 = quantize_u16(vec)
    reported_as_floats = {uid: float(w) for uid, w in raw_u16.items()}
    assert weights_match(reported_as_floats, vec)
    # sanity: the weight-setter's own quantization of the same vector
    assert quantize_weights(vec).keys() == raw_u16.keys()


# --------------------------------------------------------------------------------------
# freshness
# --------------------------------------------------------------------------------------


def test_never_refreshed_neurons_raises_and_age_is_none():
    adapter = make_adapter(FakeTransport(view=make_view()))
    with pytest.raises(ChainStateUnavailable):
        adapter.neurons()
    assert adapter.snapshot_age(now=10.0) is None
    assert adapter.has_fresh_snapshot(now=10.0, max_age_seconds=100.0) is False
    assert adapter.current_block() == 0


def test_refresh_populates_snapshot_and_freshness():
    clock = [1000.0]
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, last_update={0: 950})
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=t,
        clock=lambda: clock[0],
    )
    adapter.refresh()
    assert adapter.current_block() == 1000
    assert len(adapter.neurons()) == 3
    assert adapter.own_uid == 0
    assert adapter.blocks_since_last_update() == 50
    assert adapter.has_fresh_snapshot(now=1000.0, max_age_seconds=120.0)
    assert adapter.snapshot_age(now=1030.0) == 30.0


def test_refresh_honours_ttl_and_never_raises_on_transport_failure():
    clock = [1000.0]
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(
            validator_hotkey="hk-0", netuid=1, metagraph_ttl_seconds=60.0
        ),
        transport=t,
        clock=lambda: clock[0],
    )
    adapter.refresh()
    first = adapter.snapshot_age(now=clock[0])
    assert first == 0.0
    # inside TTL: skipped (no error even if transport would raise)
    t.raise_on = {"metagraph"}
    clock[0] = 1030.0
    adapter.refresh()  # skipped by TTL
    assert adapter.last_refresh_error is None
    # past TTL: attempts, transport raises, snapshot KEPT, error recorded, NO raise
    clock[0] = 1100.0
    adapter.refresh()
    assert adapter.last_refresh_error is not None
    assert len(adapter.neurons()) == 3  # last-good kept


# --------------------------------------------------------------------------------------
# metagraph -> ChainNeuron mapping
# --------------------------------------------------------------------------------------


def test_metagraph_maps_every_field_including_validator_permit():
    t = FakeTransport(view=make_view(3, own=1), uid_map={"hk-1": 1})
    adapter = make_adapter(t, validator_hotkey="hk-1")
    adapter.refresh()
    neurons = {n.uid: n for n in adapter.neurons()}
    assert neurons[1].is_validator is True
    assert neurons[0].is_validator is False
    assert neurons[2].hotkey == "hk-2"
    assert neurons[2].coldkey == "ck-2"
    assert neurons[2].ip == "10.0.0.2"
    assert neurons[2].axon_port == 8302
    assert neurons[2].alpha_stake == 200.0
    assert neurons[1].last_update == 901
    assert neurons[2].registration_block == 802


def test_neurons_at_is_exact_block_pinned_and_does_not_mutate_head_cache():
    transport = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(transport)
    adapter.refresh()

    historical = adapter.neurons_at(777)
    assert transport.metagraph_calls[-1] == (1, 777)
    assert [neuron.uid for neuron in historical] == [0, 1, 2]
    assert historical[2].registration_block == 802
    assert adapter.current_block() == 1000
    assert adapter.neurons()[2].last_update == 902

    transport.raise_on = {"metagraph"}
    with pytest.raises(ChainStateUnavailable, match="at block 777"):
        adapter.neurons_at(777)
    # No silent fallback to the still-good current-head cache.
    assert adapter.neurons()[2].hotkey == "hk-2"


def test_neurons_at_rejects_transport_head_fallback():
    class HeadFallbackTransport(FakeTransport):
        def metagraph(self, netuid, block_number=None):
            # Models a pruned/old SDK silently ignoring the historical block.
            return self._view

    transport = HeadFallbackTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(transport)
    with pytest.raises(ChainStateUnavailable, match="not the requested"):
        adapter.neurons_at(777)


def test_block_time_and_tempo_use_live_chain_semantics():
    transport = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, block=1000)
    adapter = make_adapter(transport)

    assert adapter.block_time(10) == datetime.fromtimestamp(120, tz=timezone.utc)
    assert adapter.block_time(1001) is None
    # In pinned v10.5.0 tempo is already the runtime's exact period.
    assert adapter.tempo() == 100

    transport.raise_on = {"block_time"}
    with pytest.raises(ChainStateUnavailable, match="block_time"):
        adapter.block_time(10)
    with pytest.raises(ValueError, match="non-negative"):
        adapter.block_time(-1)


def test_finalized_block_is_independent_of_best_head() -> None:
    transport = FakeTransport(
        view=make_view(3), uid_map={"hk-0": 0}, block=1_020, finalized_block=1_013
    )
    adapter = make_adapter(transport)
    adapter.refresh()

    assert adapter.current_block() == 1_020
    assert adapter.finalized_block() == 1_013

    transport.raise_on = {"finalized_block"}
    with pytest.raises(ChainStateUnavailable, match="GRANDPA-finalized"):
        adapter.finalized_block()


def test_epoch_boundaries_follow_exact_historical_index_transitions() -> None:
    # Irregular gaps model a tempo reset, an owner-triggered early epoch and a
    # deferred epoch. There is deliberately no zero-offset arithmetic relation.
    transport = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        block=360,
        finalized_block=350,
        epoch_closes={39: 100, 40: 250, 41: 310, 42: 333},
    )
    adapter = make_adapter(transport)

    assert adapter.latest_closed_epoch(netuid=1) == EpochBoundary(42, 333)
    assert adapter.epoch_close_block(netuid=1, epoch_id=40) == 250
    assert adapter.epoch_close_block(netuid=1, epoch_id=43) is None


def test_epoch_boundary_search_stays_above_pre_migration_storage() -> None:
    """Old blocks legitimately lack SubnetEpochIndex under their old metadata.

    A post-migration transition remains provable from a post-migration
    predecessor; boundary discovery must not insist on querying block 1.
    """

    class MigratedScheduleTransport(FakeTransport):
        migration_block = 500

        def epoch_index(self, netuid, block_number):
            if block_number < self.migration_block:
                raise LookupError("SubnetEpochIndex did not exist before migration")
            if block_number < 650:
                return 40  # the migration-seeded counter (not an epoch close)
            if block_number < 800:
                return 41
            return 42

        def epoch_schedule(self, netuid, block_number):
            index = self.epoch_index(netuid, block_number)
            last = 500 if index == 40 else 650 if index == 41 else 800
            return EpochScheduleView(
                block=block_number,
                last_epoch_block=last,
                pending_epoch_at=0,
                subnet_epoch_index=index,
                tempo=100,
                blocks_since_last_step=max(0, block_number - last),
            )

    adapter = make_adapter(
        MigratedScheduleTransport(
            view=make_view(3),
            uid_map={"hk-0": 0},
            block=900,
            finalized_block=900,
        )
    )

    assert adapter.latest_closed_epoch(netuid=1) == EpochBoundary(42, 800)
    assert adapter.epoch_close_block(netuid=1, epoch_id=41) == 650
    with pytest.raises(ChainStateUnavailable, match="migration-seeded"):
        adapter.epoch_close_block(netuid=1, epoch_id=40)


def test_epoch_boundary_rejects_a_migration_counter_jump() -> None:
    class JumpTransport(FakeTransport):
        def epoch_index(self, netuid, block_number):
            return 0 if block_number < 500 else 10

        def epoch_schedule(self, netuid, block_number):
            index = self.epoch_index(netuid, block_number)
            return EpochScheduleView(
                block=block_number,
                last_epoch_block=500 if block_number >= 500 else 0,
                pending_epoch_at=0,
                subnet_epoch_index=index,
                tempo=100,
                blocks_since_last_step=max(0, block_number - 500),
            )

    adapter = make_adapter(
        JumpTransport(
            view=make_view(3), uid_map={"hk-0": 0}, block=600, finalized_block=600
        )
    )
    with pytest.raises(ChainStateUnavailable, match=r"expected 9->10"):
        adapter.epoch_close_block(netuid=1, epoch_id=10)


def test_epoch_boundary_rejects_last_epoch_block_that_did_not_move_with_index() -> None:
    class BadLastEpochTransport(FakeTransport):
        def epoch_schedule(self, netuid, block_number):
            state = super().epoch_schedule(netuid, block_number)
            if block_number == 333:
                return EpochScheduleView(
                    block=state.block,
                    last_epoch_block=320,
                    pending_epoch_at=state.pending_epoch_at,
                    subnet_epoch_index=state.subnet_epoch_index,
                    tempo=state.tempo,
                    blocks_since_last_step=state.blocks_since_last_step,
                )
            return state

    adapter = make_adapter(
        BadLastEpochTransport(
            view=make_view(3),
            uid_map={"hk-0": 0},
            block=350,
            finalized_block=350,
            epoch_closes={40: 250, 41: 310, 42: 333},
        )
    )
    with pytest.raises(ChainStateUnavailable, match="LastEpochBlock=320"):
        adapter.latest_closed_epoch(netuid=1)


def test_epoch_boundary_requires_archive_history() -> None:
    transport = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        block=350,
        finalized_block=350,
        epoch_closes={40: 250, 41: 310, 42: 333},
    )
    transport.raise_on = {"epoch_index"}
    adapter = make_adapter(transport)
    with pytest.raises(ChainStateUnavailable, match="historical SubnetEpochIndex"):
        adapter.epoch_close_block(netuid=1, epoch_id=42)


def test_wallet_identity_and_signing_seams_fail_fast():
    class SigningTransport(FakeTransport):
        def __init__(self, *args, signer="hk-0", **kwargs):
            super().__init__(*args, **kwargs)
            self.signer = signer

        def signer_hotkey(self):
            return self.signer

        def sign_hotkey(self, payload):
            assert payload == b"canonical-report"
            return b"\x01" * 64

    transport = SigningTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(transport)
    assert adapter.sign(b"canonical-report") == "01" * 64
    assert BittensorHotkeySigner(adapter).sign(b"canonical-report") == "01" * 64

    wrong = SigningTransport(
        view=make_view(3), uid_map={"other-hotkey": 0}, signer="other-hotkey"
    )
    with pytest.raises(RuntimeError, match="does not match"):
        make_adapter(wrong)
    assert wrong.closed == 1

    replacement = SigningTransport(
        view=make_view(3), uid_map={"rotated-hotkey": 0}, signer="rotated-hotkey"
    )
    adapter._connect_transport = lambda: replacement
    with pytest.raises(RuntimeError, match="does not match"):
        adapter._reconnect()
    assert replacement.closed == 1


@pytest.mark.parametrize("raw_signature", (b"\x01" * 63, b"\x01" * 65, "not-bytes"))
def test_wallet_signer_requires_an_exact_64_byte_signature(raw_signature):
    class MalformedSigningTransport(FakeTransport):
        def signer_hotkey(self):
            return "hk-0"

        def sign_hotkey(self, payload):  # noqa: ARG002
            return raw_signature

    adapter = make_adapter(
        MalformedSigningTransport(view=make_view(3), uid_map={"hk-0": 0})
    )
    with pytest.raises(RuntimeError, match="exact 64-byte"):
        adapter.sign(b"canonical-report")


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"validator_hotkey": ""}, "validator_hotkey"),
        ({"validator_hotkey": "hk", "netuid": -1}, "netuid"),
        ({"validator_hotkey": "hk", "version_key": -1}, "version_key"),
        (
            {"validator_hotkey": "hk", "wallet_name": "wallet-only"},
            "wallet_name and wallet_hotkey",
        ),
        ({"validator_hotkey": "hk", "hotkey_seed_env": ""}, "hotkey_seed_env"),
        ({"validator_hotkey": "hk", "rpc_timeout_seconds": 0}, "positive"),
        (
            {"validator_hotkey": "hk", "weight_readback_attempts": 0},
            "at least 1",
        ),
        (
            {"validator_hotkey": "hk", "weight_readback_delay_seconds": -1},
            "non-negative",
        ),
        (
            {"validator_hotkey": "hk", "reconnect_after_consecutive_failures": 0},
            "at least 1",
        ),
    ],
)
def test_bittensor_adapter_config_rejects_invalid_startup_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BittensorAdapterConfig(**kwargs)


def test_bittensor_adapter_default_version_fences_current_schema():
    config = BittensorAdapterConfig(validator_hotkey="hk")
    assert config.version_key == 18
    assert config.weight_readback_attempts == 5
    assert config.weight_readback_delay_seconds == 12.0


@pytest.mark.parametrize(
    "fallbacks,match",
    (
        (("",), "empty"),
        (("wss://archive-b", "wss://archive-b"), "duplicates"),
        (("wss://archive-a",), "primary endpoint"),
    ),
)
def test_bittensor_adapter_config_rejects_invalid_fallback_endpoints(fallbacks, match):
    with pytest.raises(ValueError, match=match):
        BittensorAdapterConfig(
            validator_hotkey="hk",
            endpoint="wss://archive-a",
            fallback_endpoints=fallbacks,
        )


def test_bittensor_adapter_config_normalizes_fallback_endpoints():
    config = BittensorAdapterConfig(
        validator_hotkey="hk",
        endpoint="wss://archive-a",
        fallback_endpoints=("  wss://archive-b  ",),
    )
    assert config.fallback_endpoints == ("wss://archive-b",)


def test_metagraph_ip_defaults_to_zero_when_axon_absent():
    view = make_view(2)
    stripped = MetagraphView(
        block=view.block,
        hotkeys=view.hotkeys,
        coldkeys=view.coldkeys,
        axon_ips=[],  # no axons served (the [PENDING DECISION] path)
        alpha_stake=view.alpha_stake,
        emission=view.emission,
        validator_permit=view.validator_permit,
        last_update=view.last_update,
    )
    t = FakeTransport(view=stripped, uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    adapter.refresh()
    assert all(n.ip == "0.0.0.0" for n in adapter.neurons())


# --------------------------------------------------------------------------------------
# set_weights classification + quantization + version_key
# --------------------------------------------------------------------------------------


async def test_set_weights_success_quantizes_and_resets_failure_counter():
    t = FakeTransport(view=make_view(4), uid_map={"hk-0": 0}, set_result=(True, "ok"))
    adapter = make_adapter(t)
    adapter.refresh()
    adapter._consecutive_failures = 2  # a prior read failure
    result = await adapter.set_weights({1: 0.5, 2: 0.3, 3: 0.2}, version_key=0)
    assert result.success is True
    uids, vals, _vk = t.set_calls[-1]
    assert uids == [1, 2, 3]
    assert sum(vals) == U16_MAX
    assert result.submitted == max_normalize_u16(dict(zip(uids, vals, strict=True)))
    assert max(result.submitted.values()) == U16_MAX
    assert adapter._consecutive_failures == 0  # clean submit resets


async def test_set_weights_version_key_passthrough_and_config_default():
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t, version_key=5)
    adapter.refresh()
    await adapter.set_weights({1: 1.0}, version_key=7)  # explicit wins
    assert t.set_calls[-1][2] == 7
    await adapter.set_weights({1: 1.0}, version_key=0)  # falls back to config 5
    assert t.set_calls[-1][2] == 5


async def test_set_weights_tempo_pregate_message_contains_tempo():
    # rate_limit window open -> pre-gate, message MUST contain "tempo".
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        last_update={0: 995},
        rate_limit=50,
        block=1000,
    )
    adapter = make_adapter(t)
    adapter.refresh()  # blocks_since = 1000-995 = 5 <= 50
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    assert result.success is False
    assert "tempo" in result.message.lower()
    assert not t.set_calls  # never fired the doomed commit


async def test_set_weights_chain_rate_limit_rejection_mapped_to_tempo():
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        set_result=(False, "SettingWeightsTooFast"),
    )
    adapter = make_adapter(t)
    adapter.refresh()
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    assert result.success is False
    assert "tempo" in result.message.lower()
    assert adapter._consecutive_failures == 0  # a chain answer is NOT transport trouble


async def test_set_weights_other_chain_rejection_preserved_not_tempo():
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        set_result=(False, "Unregistered hotkey"),
    )
    adapter = make_adapter(t)
    adapter.refresh()
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    assert result.success is False
    assert "tempo" not in result.message.lower()
    assert "Unregistered" in result.message
    assert adapter._consecutive_failures == 0  # healthy socket, counter untouched


async def test_set_weights_transport_raise_counts_toward_reconnect():
    t = FakeTransport(
        view=make_view(3), uid_map={"hk-0": 0}, set_result=RuntimeError("socket")
    )
    adapter = make_adapter(t)
    adapter.refresh()
    with pytest.raises(OSError, match="transport failure"):
        await adapter.set_weights({1: 1.0}, version_key=0)
    assert adapter._consecutive_failures == 1  # a RAISE counts
    assert adapter._condemned is True  # readback reconnects before deciding fate


# ------------------------------------------------------------------------------------)
# --------------------------------------------------------------------------------------


def test_parse_chain_result_classifies_every_shape_without_implicit_success():
    # 1. v10 ExtrinsicResponse: read .success/.message/.extrinsic_receipt — a
    #    truthy REJECTION object must classify as a FAILURE, never bool(obj)==True.
    reject = FakeExtrinsicResponse(False, "chain rejected", FakeReceipt("0xabc"))
    assert bool(reject) is True  # would have been a false success under bool(result)
    out = _parse_chain_result(reject)
    assert out.success is False and out.message == "chain rejected"
    ok = FakeExtrinsicResponse(True, "included", FakeReceipt("0xdeadbeef"))
    out = _parse_chain_result(ok)
    assert out.success is True and out.receipt_hash == "0xdeadbeef"
    # 2. legacy (bool, msg) tuple; 3. bare bool
    assert _parse_chain_result((True, "ok")).success is True
    assert _parse_chain_result((False, "no")).success is False
    assert _parse_chain_result(True).success is True
    assert _parse_chain_result(False).success is False
    # 4. anything else -> RAISE (a FAILURE, never an implicit success)
    with pytest.raises(TypeError):
        _parse_chain_result(object())
    with pytest.raises(TypeError):
        _parse_chain_result(None)


async def test_set_weights_v10_rejection_object_is_never_a_false_success():
    # The exact an internal review regression: a v10 ExtrinsicResponse rejection reaching the
    # adapter must yield SetWeightsResult(success=False) — publishing a vector that
    # never landed is the failure mode.
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        set_result=FakeExtrinsicResponse(False, "SubtensorApi.rejected"),
    )
    adapter = make_adapter(t)
    adapter.refresh()
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    assert result.success is False
    assert "rejected" in result.message.lower()
    assert adapter._consecutive_failures == 0  # a chain answer, not transport trouble


async def test_structured_rate_limit_error_is_safely_rendered_and_normalized():
    class OpaqueSecret:
        def __str__(self):
            raise AssertionError("opaque dispatch fields must never be stringified")

        def __repr__(self):
            raise AssertionError("opaque dispatch fields must never be repr'd")

    transport = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        set_result=FakeExtrinsicResponse(
            False,
            "",
            error={
                "name": "SettingWeightsTooFast",
                "module": "SubtensorModule",
                "credential": "must-not-appear",
                "opaque": OpaqueSecret(),
            },
        ),
    )
    adapter = make_adapter(transport)
    adapter.refresh()

    result = await adapter.set_weights({1: 1.0}, version_key=0)

    assert result.success is False
    assert result.message.startswith("tempo gate: chain rate-limit rejection")
    assert "SettingWeightsTooFast" in result.message
    assert "SubtensorModule" in result.message
    assert "must-not-appear" not in result.message


async def test_set_weights_v10_success_object_is_a_success():
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        set_result=FakeExtrinsicResponse(True, "included", FakeReceipt("0xfeed")),
    )
    adapter = make_adapter(t)
    adapter.refresh()
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    assert result.success is True
    assert result.block == 1001  # exact finalized LastUpdate, not a best-head guess
    assert result.submitted == {1: U16_MAX}


async def test_non_cr_success_polls_finalized_proof_without_a_second_write():
    """Archive lag is waited out inside one submission, never retried as a write."""

    class LaggedProofTransport(FakeTransport):
        def submitted_weights_at_finalized_head(self, netuid, hotkey):
            self.submitted_weights_calls += 1
            if self.submitted_weights_calls < 3:
                return SubmittedWeights(weights={2: float(U16_MAX)}, block=900)
            return SubmittedWeights(weights={1: float(U16_MAX)}, block=1001)

    transport = LaggedProofTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        set_result=FakeExtrinsicResponse(True, "SDK says included"),
        store_successful_non_cr_write=False,
    )
    adapter = make_adapter(
        transport,
        weight_readback_attempts=5,
        weight_readback_delay_seconds=0.0,
    )
    adapter.refresh()

    result = await adapter.set_weights({1: 1.0}, version_key=0)

    assert result.success is True
    assert result.block == 1001
    assert result.submitted == {1: U16_MAX}
    assert transport.submitted_weights_calls == 3
    assert len(transport.set_calls) == 1  # polling never emits another extrinsic


@pytest.mark.parametrize(
    ("stored", "last_update", "message"),
    [
        ([], 1000, "no weight record"),
        ([(2, U16_MAX)], 1001, "differs from the emitted max-grid"),
        ([(1, U16_MAX)], 999, "LastUpdate did not advance"),
        # The same bytes at the pre-submit block prove only that an older write
        # already existed. They must not turn an SDK no-op into a fresh success.
        ([(1, U16_MAX)], 1000, "LastUpdate did not advance"),
    ],
)
async def test_non_cr_sdk_success_requires_exact_fresh_finalized_storage_proof(
    stored, last_update, message
):
    """A claimed success cannot reproduce a false-success incident seen in production."""
    transport = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        weights={0: stored},
        last_update={0: last_update},
        set_result=FakeExtrinsicResponse(True, "SDK says included"),
        store_successful_non_cr_write=False,
    )
    adapter = make_adapter(
        transport,
        weight_readback_attempts=3,
        weight_readback_delay_seconds=0.0,
    )
    adapter.refresh()

    with pytest.raises(OSError, match=message):
        await adapter.set_weights({1: 1.0}, version_key=0)

    # The write's fate is UNKNOWN, never an explicit rejection/success. The
    # weight-setter therefore retains its durable intent for later reconciliation.
    assert adapter._condemned is True
    assert adapter._consecutive_failures >= 1
    assert transport.submitted_weights_calls == 3
    assert len(transport.set_calls) == 1


async def test_commit_reveal_acceptance_stays_pending_until_vector_readback():
    transport = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        commit_reveal=True,
        timelocked_commits={0: ["hk-0"]},
        set_result=FakeExtrinsicResponse(True, "commit finalized"),
    )
    adapter = make_adapter(transport)
    adapter.refresh()

    result = await adapter.set_weights({1: 1.0}, version_key=12)

    assert result.success is False
    assert result.pending_reveal is True
    assert result.submitted == {1: U16_MAX}
    assert "awaiting automatic reveal" in result.message
    assert adapter.commit_reveal_enabled() is True
    assert adapter.weight_commit_pending("hk-0") is True
    assert adapter.commitment_rate_limit() == 7
    with pytest.raises(PendingWeightReveal, match="pending reveal"):
        adapter.submitted_weights("hk-0")


def test_commitment_capacity_uses_current_epoch_tracker_and_exact_pallet_charge():
    transport = FakeTransport(
        view=make_view(3),
        block=1000,
        epoch_closes={7: 900},
        commitment_max_space=3100,
        commitment_usage_epoch=7,
        commitment_used_space=2875,
    )
    capacity = make_adapter(transport).commitment_capacity(1, "hk-authority")

    assert capacity.block == 1000
    assert capacity.current_epoch == 7
    assert capacity.usage_epoch == 7
    assert capacity.reported_used_space == 2875
    assert capacity.used_space == 2875
    assert capacity.remaining_space == 225
    assert capacity.required_space(0) == 100
    assert capacity.required_space(99) == 100
    assert capacity.required_space(128) == 128
    assert capacity.can_fit(128) is True
    assert capacity.writes_remaining(100) == 2
    assert transport.commitment_usage_calls == [(1, "hk-authority", 1000)]


@pytest.mark.parametrize("usage_epoch", [None, 6])
def test_commitment_capacity_absent_or_stale_tracker_resets_effective_usage(
    usage_epoch,
):
    transport = FakeTransport(
        view=make_view(3),
        block=1000,
        epoch_closes={7: 900},
        commitment_max_space=3100,
        commitment_usage_epoch=usage_epoch,
        commitment_used_space=0 if usage_epoch is None else 3000,
    )
    capacity = make_adapter(transport).commitment_capacity(1, "hk-authority")

    assert capacity.current_epoch == 7
    assert capacity.usage_epoch == usage_epoch
    assert capacity.reported_used_space == (0 if usage_epoch is None else 3000)
    assert capacity.used_space == 0
    assert capacity.remaining_space == 3100
    assert capacity.writes_remaining(128) == 24


def test_commitment_capacity_fails_closed_on_unreadable_or_inconsistent_state():
    unreadable = FakeTransport(view=make_view(3), epoch_closes={7: 900})
    unreadable.raise_on.add("commitment_usage")
    with pytest.raises(ChainStateUnavailable, match="Commitments capacity"):
        make_adapter(unreadable).commitment_capacity(1, "hk-authority")

    overdrawn = FakeTransport(
        view=make_view(3),
        epoch_closes={7: 900},
        commitment_max_space=100,
        commitment_usage_epoch=7,
        commitment_used_space=101,
    )
    with pytest.raises(ChainStateUnavailable, match="exceeds MaxSpace"):
        make_adapter(overdrawn).commitment_capacity(1, "hk-authority")


def test_commitment_capacity_rejects_wrong_subnet_and_empty_account_locally():
    adapter = make_adapter(FakeTransport(view=make_view(3)))
    with pytest.raises(ValueError, match="bound to subnet"):
        adapter.commitment_capacity(85, "hk-authority")
    with pytest.raises(ValueError, match="must be non-empty"):
        adapter.commitment_capacity(1, "")


async def test_unknown_commit_reveal_mode_fails_closed_before_success():
    transport = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        set_result=FakeExtrinsicResponse(True, "accepted"),
        commit_reveal=None,
    )
    adapter = make_adapter(transport)

    with pytest.raises(OSError, match="boolean commit-reveal mode"):
        await adapter.set_weights({1: 1.0}, version_key=12)
    with pytest.raises(ChainStateUnavailable, match="not bool"):
        adapter.commit_reveal_enabled()


async def test_set_weights_unrecognized_result_is_a_transport_failure_not_success():
    # An unrecognized SDK shape must NOT become an implicit success.
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, set_result=object())
    adapter = make_adapter(t)
    adapter.refresh()
    with pytest.raises(OSError, match="transport failure"):
        await adapter.set_weights({1: 1.0}, version_key=0)
    assert adapter._consecutive_failures == 1  # the raise counts toward reconnect


async def test_set_weights_refuses_orphan_uid_without_donating_to_survivors():
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})  # uids 0,1,2
    adapter = make_adapter(t)
    adapter.refresh()
    # uid 99 is not in the metagraph. Dropping it would turn uid 1's 50% into
    # 100%, so the exact authority vector must fail before any transport write.
    result = await adapter.set_weights({1: 0.5, 99: 0.5}, version_key=0)
    assert result.success is False
    assert "orphan_uids=[99]" in result.message
    assert result.submitted == {}
    assert t.set_calls == []


async def test_set_weights_refuses_uid_recycled_to_a_different_hotkey():
    # an internal review: epoch uid 2 was hotkey A, but by submission uid 2 is recycled to
    # a NEW hotkey (metagraph now binds uid 2 -> "hk-2"). Reconciling on the
    # (uid, hotkey) BINDING must reject the whole attempt: paying uid 2 would pay
    # the wrong occupant, while dropping it would donate its share to uid 1.
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})  # uid 2 -> "hk-2" now
    adapter = make_adapter(t)
    adapter.refresh()
    result = await adapter.set_weights(
        {1: 0.5, 2: 0.5},
        version_key=0,
        hotkeys={1: "hk-1", 2: "hk-OLD-A"},  # intended: uid 2 was hotkey A
    )
    assert result.success is False
    assert "recycled_uids=[2]" in result.message
    assert result.submitted == {}
    assert t.set_calls == []


async def test_set_weights_keeps_uid_whose_hotkey_binding_still_matches():
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    adapter.refresh()
    result = await adapter.set_weights(
        {1: 0.5, 2: 0.5},
        version_key=0,
        hotkeys={1: "hk-1", 2: "hk-2"},  # both bindings still hold
    )
    assert result.success is True
    uids, vals, _ = t.set_calls[-1]
    assert uids == [1, 2]
    assert dict(zip(uids, vals, strict=True)) == quantize_u16({1: 0.5, 2: 0.5})
    assert result.submitted == max_normalize_u16(
        quantize_u16({1: 0.5, 2: 0.5})
    )


async def test_set_weights_preserves_exact_authority_sum_grid_arrays():
    """Authenticated u16 pairs cross the adapter without drop or requantization."""
    authority_u16 = {0: 13_107, 1: 34_952, 2: 17_476}
    assert sum(authority_u16.values()) == U16_MAX
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    adapter.refresh()

    result = await adapter.set_weights(
        {uid: float(value) for uid, value in authority_u16.items()},
        version_key=16,
        hotkeys={0: "hk-0", 1: "hk-1", 2: "hk-2"},
    )

    assert result.success is True
    assert t.set_calls == [([0, 1, 2], [13_107, 34_952, 17_476], 16)]
    assert result.submitted == max_normalize_u16(authority_u16)


async def test_set_weights_rejects_a_partial_binding_map_before_write():
    # Once binding safety is requested, every positive target (including burn)
    # must be named. Falling back to uid liveness can pay a recycled occupant.
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})  # uids 0,1,2 live
    adapter = make_adapter(t)
    adapter.refresh()
    result = await adapter.set_weights(
        {2: 1.0},  # a live uid the binding map does not mention
        version_key=0,
        hotkeys={1: "hk-1"},  # partial binding: uid 2 absent
    )
    assert result.success is False
    assert "incomplete uid/hotkey binding map" in result.message
    assert "2" in result.message
    assert t.set_calls == []


async def test_set_weights_uses_a_fresh_metagraph_for_binding_reconciliation():
    stale = make_view(3)
    t = FakeTransport(view=stale, uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    adapter.refresh()  # cache says uid 2 -> hk-2

    t._view = MetagraphView(
        block=stale.block + 1,
        hotkeys=["hk-0", "hk-1", "hk-NEW"],
        coldkeys=stale.coldkeys,
        axon_ips=stale.axon_ips,
        alpha_stake=stale.alpha_stake,
        emission=stale.emission,
        validator_permit=stale.validator_permit,
        last_update=stale.last_update,
    )
    result = await adapter.set_weights(
        {1: 0.5, 2: 0.5},
        version_key=0,
        hotkeys={1: "hk-1", 2: "hk-2"},
    )

    assert result.success is False
    assert "recycled_uids=[2]" in result.message
    assert result.submitted == {}
    assert t.set_calls == []


async def test_set_weights_fails_cleanly_when_fresh_metagraph_is_unavailable():
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    adapter.refresh()
    t.raise_on.add("metagraph")

    result = await adapter.set_weights({1: 1.0}, version_key=0, hotkeys={1: "hk-1"})

    assert result.success is False
    assert "fresh metagraph unavailable" in result.message
    assert t.set_calls == []


async def test_set_weights_empty_after_quantization_is_a_clean_failure():
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    adapter.refresh()
    result = await adapter.set_weights({1: 0.0}, version_key=0)  # no positive weight
    assert result.success is False
    assert not t.set_calls


# --------------------------------------------------------------------------------------
# submitted_weights readback + commit-reveal awareness
# --------------------------------------------------------------------------------------


def test_submitted_weights_returns_raw_u16_with_block():
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        weights={0: [(1, 40000), (2, 25535)]},
        last_update={0: 1234},
    )
    adapter = make_adapter(t)
    got = adapter.submitted_weights("hk-0")
    assert isinstance(got, SubmittedWeights)
    assert got.weights == {1: 40000.0, 2: 25535.0}  # RAW u16, not renormalized
    assert got.block == 1234


def test_submitted_weights_none_when_registered_but_no_weights():
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, weights={0: []})
    adapter = make_adapter(t)
    assert adapter.submitted_weights("hk-0") is None  # positive "no weights"


def test_submitted_weights_pending_commit_raises_unknown_not_denied():
    # v10: a timelocked commit keyed (netuid, epoch) is pending for our hotkey while
    # the stale pre-commit Weights are still on chain -> UNKNOWN, never DENIED.
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        weights={0: [(1, 65535)]},  # stale pre-commit vector present...
        timelocked_commits={7: ["hk-0"]},  # ...but a timelocked commit pends...
        epoch=7,  # ...in the current epoch
    )
    adapter = make_adapter(t)
    with pytest.raises(ChainStateUnavailable):
        adapter.submitted_weights("hk-0")


def test_submitted_weights_pending_commit_for_other_epoch_does_not_block():
    # A timelocked commit in a DIFFERENT epoch is not ours-pending-now: read normally.
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        weights={0: [(1, 65535)]},
        timelocked_commits={6: ["hk-0"]},  # previous epoch only
        epoch=7,
    )
    adapter = make_adapter(t)
    got = adapter.submitted_weights("hk-0")
    assert got is not None
    assert got.weights == {1: 65535.0}


def test_submitted_weights_unregistered_hotkey_raises():
    t = FakeTransport(view=make_view(3), uid_map={})  # not registered
    adapter = make_adapter(t)
    with pytest.raises(ChainStateUnavailable):
        adapter.submitted_weights("hk-nope")


def test_submitted_weights_transport_failure_raises_and_counts():
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, weights={0: [(1, 1)]})
    t.raise_on = {"query_weights"}
    adapter = make_adapter(t)
    with pytest.raises(ChainStateUnavailable):
        adapter.submitted_weights("hk-0")
    assert adapter._consecutive_failures == 1


def test_submitted_weights_round_trips_a_submitted_vector():
    # Submit -> chain stores our u16 -> read back raw -> weights_match our intent.
    vec = {1: 0.6, 2: 0.4}
    u16 = quantize_u16(vec)
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        weights={0: list(u16.items())},
        last_update={0: 1234},
    )
    adapter = make_adapter(t)
    got = adapter.submitted_weights("hk-0")
    assert got is not None
    assert weights_match(got.weights, vec)


# ------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------


async def test_a_cancelled_slow_submit_isolated_in_an_old_transport_generation():
    # asyncio.to_thread cannot kill A's SDK wait. Reconnect must atomically install
    # a fresh socket for B without closing or waiting on A's still-live generation.
    gate = threading.Event()
    entered = threading.Event()
    state = {"live": 0, "max": 0}
    guard = threading.Lock()

    class SlowTransport(FakeTransport):
        def set_weights(self, *, netuid, uids, weights, version_key):
            self.set_calls.append((list(uids), list(weights), version_key))
            entered.set()
            with guard:
                state["live"] += 1
                state["max"] = max(state["max"], state["live"])
            gate.wait(5)
            with guard:
                state["live"] -= 1
            return (True, "ok", False)

    t = SlowTransport(view=make_view(4), uid_map={"hk-0": 0})
    replacement = FakeTransport(view=make_view(4), uid_map={"hk-0": 0})
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=t,
        connect_transport=lambda: replacement,
    )
    adapter.refresh()

    # Submit A — let its worker thread enter transport.set_weights and hold the mutex.
    a = asyncio.create_task(adapter.set_weights({1: 1.0}, version_key=0))
    await asyncio.to_thread(entered.wait, 5)
    assert state["live"] == 1

    # The caller's timeout fires: cancel A. Its worker thread lives on.
    a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await a
    assert adapter._condemned is True
    assert t.closed == 0  # the live submit's socket is NOT closed under it

    # Submit B completes on a genuinely separate transport while A is still live.
    b = await asyncio.wait_for(
        adapter.set_weights({1: 1.0}, version_key=0), timeout=0.5
    )
    assert b.success is True
    assert replacement.set_calls
    assert state["live"] == 1
    assert t.closed == 0  # background retirement waits for A, never closes under it
    assert adapter.unreaped_transport_generations

    gate.set()
    for _ in range(100):
        if t.closed == 1 and not adapter.unreaped_transport_generations:
            break
        await asyncio.sleep(0.01)
    assert t.closed == 1
    assert adapter.unreaped_transport_generations == ()


async def test_refresh_and_readback_escape_an_abandoned_submit_worker():
    gate = threading.Event()
    submit_entered = threading.Event()
    refresh_entered = threading.Event()
    readback_entered = threading.Event()

    class SlowTransport(FakeTransport):
        def set_weights(self, *, netuid, uids, weights, version_key):
            submit_entered.set()
            gate.wait(5)
            return (True, "ok", False)

        def metagraph(self, netuid, block_number=None):
            refresh_entered.set()
            return super().metagraph(netuid, block_number)

        def pending_timelocked_commit(self, netuid, hotkey):
            readback_entered.set()
            return super().pending_timelocked_commit(netuid, hotkey)

    clock = [1000.0]
    transport = SlowTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        weights={0: [(1, U16_MAX)]},
        last_update={0: 999},
    )
    replacement = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        weights={0: [(1, U16_MAX)]},
        last_update={0: 999},
    )
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(
            validator_hotkey="hk-0", netuid=1, metagraph_ttl_seconds=120
        ),
        transport=transport,
        connect_transport=lambda: replacement,
        clock=lambda: clock[0],
    )
    adapter.refresh()
    refresh_entered.clear()
    clock[0] += 121

    submit = asyncio.create_task(adapter.set_weights({1: 1.0}, version_key=0))
    await asyncio.to_thread(submit_entered.wait, 5)
    # The submit's mandatory fresh metagraph legitimately touched the old lane;
    # clear that observation before testing post-timeout reads.
    refresh_entered.clear()
    submit.cancel()
    with pytest.raises(asyncio.CancelledError):
        await submit

    refresh = asyncio.to_thread(adapter.refresh)
    readback = asyncio.to_thread(adapter.submitted_weights, "hk-0")
    _, submitted = await asyncio.wait_for(
        asyncio.gather(refresh, readback), timeout=0.5
    )
    # Neither operation re-entered the abandoned old transport.
    assert not refresh_entered.is_set()
    assert not readback_entered.is_set()
    assert submitted is not None
    assert submitted.weights == {1: float(U16_MAX)}
    assert transport.closed == 0
    assert adapter.unreaped_transport_generations

    gate.set()
    for _ in range(100):
        if transport.closed == 1 and not adapter.unreaped_transport_generations:
            break
        await asyncio.sleep(0.01)
    assert transport.closed == 1


async def test_adapter_close_never_waits_for_a_busy_transport_generation():
    entered = threading.Event()
    release = threading.Event()

    class BusyTransport(FakeTransport):
        def finalized_block(self):
            entered.set()
            release.wait(5)
            return super().finalized_block()

    transport = BusyTransport(view=make_view(3), finalized_block=987)
    adapter = make_adapter(transport)
    live_read = asyncio.create_task(asyncio.to_thread(adapter.finalized_block))
    assert await asyncio.to_thread(entered.wait, 5)

    # Shutdown schedules retirement and returns; it must not wait on the live
    # generation mutex or on transport.close().
    await asyncio.wait_for(asyncio.to_thread(adapter.close), timeout=0.25)
    assert transport.closed == 0
    assert any(
        key.startswith("close-main:") for key in adapter.unreaped_transport_generations
    )

    release.set()
    assert await live_read == 987
    for _ in range(100):
        if transport.closed == 1 and not adapter.unreaped_transport_generations:
            break
        await asyncio.sleep(0.01)
    assert transport.closed == 1
    assert adapter.unreaped_transport_generations == ()


# --------------------------------------------------------------------------------------
# reconnect discipline
# --------------------------------------------------------------------------------------


def test_reconnect_only_after_n_consecutive_raised_failures():
    built: list[FakeTransport] = []

    def factory() -> FakeTransport:
        t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
        # the FIRST socket always raises on metagraph; the reconnect is healthy
        if not built:
            t.raise_on = {"metagraph"}
        built.append(t)
        return t

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(
            validator_hotkey="hk-0", netuid=1, reconnect_after_consecutive_failures=3
        ),
        connect_transport=factory,
    )
    assert len(built) == 1  # initial socket built via the factory
    for _ in range(3):
        adapter.refresh()  # each raises -> counts, but no reconnect yet
    assert adapter._consecutive_failures == 3
    assert len(built) == 1  # still the original socket
    adapter.refresh()  # entry sees >=3 -> reconnect to a healthy socket
    assert len(built) == 2
    assert built[0].closed == 1  # retired socket was closed
    assert adapter._consecutive_failures == 0  # reset after a clean refresh
    assert len(adapter.neurons()) == 3


def test_condemned_socket_reconnects_before_the_next_call():
    built: list[FakeTransport] = []

    def factory() -> FakeTransport:
        t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
        built.append(t)
        return t

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        connect_transport=factory,
    )
    adapter.refresh()
    assert len(built) == 1
    adapter._condemned = True  # simulate a fired set_weights timeout
    # any call that actually touches the transport must reconnect first
    adapter.submitted_weights("hk-0")
    assert len(built) == 2
    assert adapter._condemned is False


# --------------------------------------------------------------------------------------
# anchor_commitment
# --------------------------------------------------------------------------------------


async def test_anchor_commitment_writes_and_rejects_oversize():
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    txid = await adapter.anchor_commitment(b"vidaio-anchor")
    assert txid == "0xdeadbeef"
    # v10.5.0: the transport received a STR (the adapter decoded the ascii bytes),
    # never bytes — passing bytes to set_commitment(data=...) raises before submission.
    assert t.commit_calls == ["vidaio-anchor"]
    assert all(isinstance(p, str) for p in t.commit_calls)
    with pytest.raises(ValueError):
        await adapter.anchor_commitment(b"x" * 129)


async def test_anchor_txid_is_the_extrinsic_receipt_hash_not_the_message():
    # an internal review tail: with a v10 ExtrinsicResponse, the anchor txid must be the
    # extrinsic RECEIPT hash, NOT the response message.
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        commit_result=FakeExtrinsicResponse(
            True, "committed at block 42", FakeReceipt("0xRECEIPTHASH")
        ),
    )
    adapter = make_adapter(t)
    txid = await adapter.anchor_commitment(b"vidaio-anchor")
    assert txid == "0xRECEIPTHASH"


async def test_anchor_commitment_rejection_object_raises():
    t = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        commit_result=FakeExtrinsicResponse(False, "commitment rate-limited"),
    )
    adapter = make_adapter(t)
    with pytest.raises(OSError):
        await adapter.anchor_commitment(b"vidaio-anchor")


async def test_cancelled_anchor_wait_does_not_starve_chain_reads_and_reconnects():
    entered = threading.Event()
    release = threading.Event()

    class SlowAnchorTransport(FakeTransport):
        def set_commitment(self, *, netuid, payload):
            entered.set()
            release.wait(5)
            return super().set_commitment(netuid=netuid, payload=payload)

    main = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, finalized_block=987)
    slow = SlowAnchorTransport(view=make_view(3), uid_map={"hk-0": 0})
    replacement = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    transports = iter((slow, replacement))
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=main,
        connect_transport=lambda: next(transports),
    )

    anchor = asyncio.create_task(adapter.anchor_commitment(b"first-anchor"))
    assert await asyncio.to_thread(entered.wait, 5)

    # The commitment SDK wait is synchronous and cannot be killed. It runs on a
    # distinct socket, so an ordinary read remains responsive while it is stuck.
    assert (
        await asyncio.wait_for(asyncio.to_thread(adapter.finalized_block), timeout=0.25)
        == 987
    )
    anchor.cancel()
    await asyncio.sleep(0)
    assert (
        not anchor.done()
    )  # cancellation holds the mutable-slot lane until worker exit
    assert adapter._anchor_condemned is True
    assert main.closed == 0

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await anchor

    # The next write retires only the dedicated commitment socket and succeeds;
    # the main read socket was neither closed nor reused by the abandoned worker.
    assert await adapter.anchor_commitment(b"second-anchor") == "0xdeadbeef"
    assert slow.closed == 1
    assert replacement.commit_calls == ["second-anchor"]
    assert main.closed == 0


async def test_anchor_reconnect_does_not_wait_for_a_wedged_real_close(monkeypatch):
    """A timed-out real SDK generation is swapped before its close is attempted."""
    close_entered = threading.Event()
    release_close = threading.Event()

    class TimedOutAnchorTransport(FakeTransport):
        def set_commitment(self, *, netuid, payload):  # noqa: ARG002
            raise TimeoutError("SDK RPC timed out")

        def close(self):
            close_entered.set()
            release_close.wait(5)
            self.closed += 1

    # Mark this injected type as the real transport class for the retirement
    # branch; no SDK/network import or connection occurs.
    import vidaio.chain.bittensor_adapter as adapter_module

    monkeypatch.setattr(
        adapter_module, "_RealSubtensorTransport", TimedOutAnchorTransport
    )
    main = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    timed_out = TimedOutAnchorTransport(view=make_view(3), uid_map={"hk-0": 0})
    recovered = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    transports = iter((timed_out, recovered))
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=main,
        connect_transport=lambda: next(transports),
    )

    with pytest.raises(TimeoutError, match="SDK RPC timed out"):
        await adapter.anchor_commitment(b"first")

    # The next anchor uses the fresh generation even though retiring the old
    # generation has entered a close() that cannot return yet.
    assert (
        await asyncio.wait_for(adapter.anchor_commitment(b"second"), timeout=0.5)
        == "0xdeadbeef"
    )
    assert close_entered.is_set()
    assert timed_out.closed == 0
    assert recovered.commit_calls == ["second"]
    assert any(
        key.startswith("anchor:") for key in adapter.unreaped_transport_generations
    )

    release_close.set()
    for _ in range(100):
        if timed_out.closed == 1 and not adapter.unreaped_transport_generations:
            break
        await asyncio.sleep(0.01)
    assert timed_out.closed == 1
    assert adapter.unreaped_transport_generations == ()


async def test_anchor_failures_reconnect_only_the_dedicated_commitment_socket():
    main = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, finalized_block=987)
    failed = FakeTransport(
        view=make_view(3), uid_map={"hk-0": 0}, commit_result=OSError("socket down")
    )
    recovered = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    transports = iter((failed, recovered))
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(
            validator_hotkey="hk-0",
            netuid=1,
            reconnect_after_consecutive_failures=3,
        ),
        transport=main,
        connect_transport=lambda: next(transports),
    )

    for _ in range(3):
        with pytest.raises(OSError, match="socket down"):
            await adapter.anchor_commitment(b"anchor")
    assert adapter._anchor_consecutive_failures == 3
    assert adapter._consecutive_failures == 0
    assert main.closed == 0

    assert await adapter.anchor_commitment(b"anchor") == "0xdeadbeef"
    assert failed.closed == 1
    assert recovered.commit_calls == ["anchor"]
    assert adapter._anchor_consecutive_failures == 0
    assert main.closed == 0


# --------------------------------------------------------------------------------------
# set_commitment passes a STR (v10.5.0) + anchor read round-trips
# --------------------------------------------------------------------------------------


async def test_set_commitment_passes_a_str_and_read_anchor_round_trips():
    # v10.5.0 set_commitment(data: str) does data.encode() itself; the adapter must
    # hand the transport a STR, and read_anchor must decode the same ascii bytes back
    # to the SAME digest (str in -> str out -> the same digest, the third leg #3).
    netuid, epoch_id, digest = 1, 42, "a" * 64
    domain = "vidaio.epoch.anchor.v1"
    payload = f"{domain}:{netuid}:{epoch_id}:{digest}".encode("ascii")
    assert len(payload) <= 128  # the anchor fits the commitment budget

    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t)  # netuid=1, validator_hotkey hk-0 (anchor self-account)

    txid = await adapter.anchor_commitment(payload)
    assert txid == "0xdeadbeef"
    assert t.commit_calls == [payload.decode("ascii")]  # a STR reached the transport
    assert all(isinstance(p, str) for p in t.commit_calls)

    got = adapter.read_anchor(netuid=netuid, epoch_id=epoch_id, domain=domain)
    assert got == digest  # the anchored digest reads straight back


async def test_read_anchor_block_returns_the_inclusion_block():
    """an internal review (step 3): read_anchor_block returns the block the epoch's anchor
    landed at — a POSITIVE None before any anchor, and None for a different epoch."""
    netuid, epoch_id, digest = 1, 42, "a" * 64
    domain = "vidaio.epoch.anchor.v1"
    payload = f"{domain}:{netuid}:{epoch_id}:{digest}".encode("ascii")

    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, block=1234)
    adapter = make_adapter(t)  # netuid=1, validator_hotkey hk-0 (anchor self-account)

    # No commitment yet -> POSITIVE None.
    assert (
        adapter.read_anchor_block(netuid=netuid, epoch_id=epoch_id, domain=domain)
        is None
    )

    await adapter.anchor_commitment(payload)  # lands at block 1234
    assert (
        adapter.read_anchor_block(netuid=netuid, epoch_id=epoch_id, domain=domain)
        == 1234
    )
    # read_anchor still returns the anchored digest (the finding-#4 tamper leg).
    assert (
        adapter.read_anchor(netuid=netuid, epoch_id=epoch_id, domain=domain) == digest
    )

    # A DIFFERENT epoch cannot be disproved from this single-slot head state: the
    # requested historical anchor may have been overwritten. Fail closed / HOLD.
    with pytest.raises(ChainStateUnavailable, match="single current slot"):
        adapter.read_anchor_block(netuid=netuid, epoch_id=999, domain=domain)


def test_read_anchor_at_recovers_overwritten_slot_from_exact_archive_block():
    domain, netuid = "vidaio.epoch.anchor.v1", 1
    old_digest, new_digest = "a" * 64, "b" * 64
    old_payload = f"{domain}:{netuid}:41:{old_digest}"
    new_payload = f"{domain}:{netuid}:42:{new_digest}"
    transport = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        commitment_history={
            1100: (old_payload, 1100),
            # At a later block the same old record remains in the slot. It must
            # not authenticate 1200 as that record's inclusion block.
            1200: (old_payload, 1100),
            1300: (new_payload, 1300),
        },
    )
    transport._committed = new_payload  # head state has overwritten epoch 41
    transport._commit_block = 1300
    adapter = make_adapter(transport)

    assert isinstance(adapter, HistoricalEpochAnchorReadable)
    with pytest.raises(ChainStateUnavailable, match="single current slot"):
        adapter.read_anchor(netuid=netuid, epoch_id=41, domain=domain)
    assert (
        adapter.read_anchor_at(
            netuid=netuid, epoch_id=41, domain=domain, block_number=1100
        )
        == old_digest
    )
    assert transport.commitment_read_calls[-2:] == [
        ("payload", 1100),
        ("block", 1100),
    ]

    # Exact archive state is authoritative: a nonmatching payload or an older
    # record merely carried forward to this height is a definitive absence.
    assert (
        adapter.read_anchor_at(
            netuid=netuid, epoch_id=41, domain=domain, block_number=1200
        )
        is None
    )
    assert (
        adapter.read_anchor_at(
            netuid=netuid, epoch_id=41, domain=domain, block_number=1300
        )
        is None
    )


def test_raw_commitment_record_preserves_v1_payload_and_original_archive_block():
    old_payload = "vidaio.commitment.v1:competition:" + "a" * 64
    new_payload = "vidaio.commitment.v1:competition:" + "b" * 64
    transport = FakeTransport(
        view=make_view(3),
        uid_map={"hk-0": 0},
        commitment_history={
            1100: (old_payload, 1100),
            1200: (old_payload, 1100),
            1300: (new_payload, 1300),
        },
    )
    transport._committed = new_payload
    transport._commit_block = 1300
    adapter = make_adapter(transport)

    assert isinstance(adapter, CommitmentRecordReadable)
    head = adapter.read_commitment_record(netuid=1)
    assert head is not None
    assert head.payload == new_payload.encode("ascii")
    assert head.block == 1300

    included = adapter.read_commitment_record(netuid=1, block_number=1100)
    assert included is not None
    assert included.payload == old_payload.encode("ascii")
    assert included.block == 1100

    carried = adapter.read_commitment_record(netuid=1, block_number=1200)
    assert carried is not None
    assert carried.payload == old_payload.encode("ascii")
    assert carried.block == 1100


def test_read_anchor_at_empty_or_unreadable_archive_state_is_fail_closed():
    domain = "vidaio.epoch.anchor.v1"
    transport = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(transport)
    assert (
        adapter.read_anchor_at(netuid=1, epoch_id=41, domain=domain, block_number=1100)
        is None
    )

    transport.raise_on = {"get_commitment"}
    with pytest.raises(ChainStateUnavailable, match="at block 1100"):
        adapter.read_anchor_at(netuid=1, epoch_id=41, domain=domain, block_number=1100)


def test_every_anchor_reader_rejects_a_foreign_netuid_before_rpc():
    transport = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(transport)
    calls = (
        lambda: adapter.read_anchor(netuid=85, epoch_id=1, domain="domain"),
        lambda: adapter.read_anchor_at(
            netuid=85, epoch_id=1, domain="domain", block_number=100
        ),
        lambda: adapter.read_anchor_block(netuid=85, epoch_id=1, domain="domain"),
        lambda: adapter.read_commitment_record(netuid=85),
    )
    for call in calls:
        with pytest.raises(ValueError, match="bound to subnet 1, not 85"):
            call()
    assert transport.commitment_read_calls == []


async def test_block_hash_returns_the_substrate_hash_0x_stripped():
    """an internal review: block_hash(n) returns the real substrate hash, 0x-stripped and
    lowercased, for the round-6 beacon block_hash(close_block + K)."""
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, block=1234)
    adapter = make_adapter(t)
    h = adapter.block_hash(41)
    assert (
        h == f"{41:064x}"
    )  # the transport's 0x-prefixed hash, 0x-stripped + lowercased
    assert len(h) == 64


async def test_read_anchor_block_raises_when_the_block_read_fails():
    """The commitment exists but its inclusion block is unreadable => HOLD (raise), never a
    substituted None (which would read as 'no anchor')."""
    from vidaio.chain.adapter import ChainStateUnavailable

    netuid, epoch_id, digest = 1, 42, "a" * 64
    domain = "vidaio.epoch.anchor.v1"
    payload = f"{domain}:{netuid}:{epoch_id}:{digest}".encode("ascii")

    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, block=1234)
    adapter = make_adapter(t)
    await adapter.anchor_commitment(payload)
    t.raise_on = {"get_commitment_block"}  # the inclusion-block read now fails
    with pytest.raises(ChainStateUnavailable):
        adapter.read_anchor_block(netuid=netuid, epoch_id=epoch_id, domain=domain)


async def test_block_hash_raises_when_the_read_fails():
    """An unreadable block-hash RPC => HOLD (raise ChainStateUnavailable)."""
    from vidaio.chain.adapter import ChainStateUnavailable

    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, block=1234)
    adapter = make_adapter(t)
    t.raise_on = {"get_block_hash"}
    with pytest.raises(ChainStateUnavailable):
        adapter.block_hash(41)


async def test_anchor_non_ascii_payload_is_caught_at_our_boundary():
    # We now ALWAYS pass a str: a payload that is not decodable ascii is caught at
    # the adapter boundary (never reaching the transport / SDK mid-extrinsic).
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    with pytest.raises(OSError):
        await adapter.anchor_commitment(b"\xff\xfe not ascii")
    assert t.commit_calls == []  # the extrinsic was never submitted


def test_fake_transport_set_commitment_requires_str_like_v10():
    # The v10.5.0 SDK raises on bytes (it does data.encode()); the fake models that
    # strictly, so a regression handing the transport bytes is caught immediately.
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    with pytest.raises(TypeError):
        t.set_commitment(netuid=1, payload=b"bytes-not-str")
    assert t.set_commitment(netuid=1, payload="ok") == "0xdeadbeef"


# --------------------------------------------------------------------------------------
# v10.5.0 CRv4 storage pagination
# --------------------------------------------------------------------------------------


class FakeSubtensor:
    """Small SDK stand-in used by the private real-transport boundary tests."""

    def __init__(self, *, commits, block: int = 1000, tempo: int = 100) -> None:
        self._commits = commits
        self._block = block
        self._tempo = tempo
        self.timelocked_calls: list[tuple[int, int, int | None]] = []

    def get_current_block(self) -> int:
        return self._block

    def tempo(self, netuid: int) -> int:
        return self._tempo

    def get_timelocked_weight_commits(self, netuid, mechid=0, block=None):
        self.timelocked_calls.append((netuid, mechid, block))
        return self._commits


class FakeSubstrate:
    def __init__(self, *, timelocked_rows=()):
        self.timelocked_rows = list(timelocked_rows)
        self.timelocked_calls = []

    def get_chain_head(self):
        return "0xhead"

    def get_chain_finalised_head(self):
        return "0xfinalized"

    def get_block_number(self, block_hash=None):
        assert block_hash == "0xfinalized"
        return 999

    def get_block_hash(self, block_id):
        return f"0x{block_id:064x}"

    def query(
        self, module, storage_function, params=None, block_hash=None
    ):  # pragma: no cover - specialized capacity fakes implement this
        raise AssertionError(f"unexpected storage query {module}.{storage_function}")

    # The signer and nonce reader the stale-view guard wraps: the startup contract
    # requires these parameter names (specialized fakes implement the bodies).
    def get_account_next_index(self, account_address):  # pragma: no cover
        raise AssertionError("unexpected account_nextIndex read")

    def create_signed_extrinsic(
        self, call, keypair, era=None, nonce=None, tip=0, tip_asset_id=None, signature=None
    ):  # pragma: no cover
        raise AssertionError("unexpected signature")

    def query_map(
        self,
        module,
        storage_function,
        params=None,
        block_hash=None,
        max_results=None,
        start_key=None,
        page_size=100,
        ignore_decoding_errors=False,
    ):
        self.timelocked_calls.append(
            {
                "module": module,
                "storage_function": storage_function,
                "params": list(params or []),
                "block_hash": block_hash,
                "page_size": page_size,
                "ignore_decoding_errors": ignore_decoding_errors,
            }
        )
        return iter(self.timelocked_rows)


def _real_transport_with(
    subtensor: FakeSubtensor, *, substrate=None
) -> _RealSubtensorTransport:
    # Build the real transport WITHOUT its bittensor-importing __init__ (bittensor is
    # not installed): only _subtensor/_config are needed for pending_timelocked_commit.
    transport = object.__new__(_RealSubtensorTransport)
    transport._subtensor = subtensor
    transport._config = BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1)
    transport._wallet = object()
    transport._sdk_lock = threading.RLock()
    transport._substrate = substrate or FakeSubstrate()
    return transport


def test_pending_timelocked_commit_exhausts_all_epoch_buckets_at_pinned_head():
    class ScaleValue:
        def __init__(self, value):
            self.value = value

    class PagedRows:
        """Model query_map: .records is page one; iteration exhausts all pages."""

        def __init__(self):
            self.records = [(ScaleValue(40), ScaleValue([("hk-9", 900, b"a", 1)]))]
            self.iterated = False

        def __iter__(self):
            self.iterated = True
            yield from self.records
            # Our commit is deliberately NOT in .records/page one. The pinned SDK
            # getter reads only records[0] and therefore returns a false negative.
            yield ScaleValue(41), ScaleValue([("hk-0", 999, b"b", 2)])

    rows = PagedRows()

    class PagedSubstrate(FakeSubstrate):
        def query_map(self, **kwargs):
            self.timelocked_calls.append(kwargs)
            return rows

    substrate = PagedSubstrate()
    sub = FakeSubtensor(commits=[])  # its broken convenience getter is not consulted
    transport = _real_transport_with(sub, substrate=substrate)
    assert transport.pending_timelocked_commit(1, "hk-0") is True
    assert rows.iterated is True
    assert sub.timelocked_calls == []
    assert substrate.timelocked_calls == [
        {
            "module": "SubtensorModule",
            "storage_function": "TimelockedWeightCommits",
            "params": [1],
            "block_hash": "0xfinalized",
            "page_size": 100,
            "ignore_decoding_errors": False,
        }
    ]


def test_pending_timelocked_commit_false_when_hotkey_absent():
    substrate = FakeSubstrate(
        timelocked_rows=[
            (40, [("hk-9", 900, b"a", 1)]),
            (41, [("hk-8", 999, b"b", 2)]),
        ]
    )
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    assert transport.pending_timelocked_commit(1, "hk-0") is False


def test_pending_timelocked_commit_finds_previous_bucket_after_epoch_rollover():
    # The runtime can tag a fire-block commit to the next epoch, and reconciliation
    # can run after the head advances again. Presence in ANY live bucket must HOLD.
    substrate = FakeSubstrate(
        timelocked_rows=[
            (42, [("hk-0", 1000, b"c", 123)]),
            (43, [("hk-9", 1001, b"d", 124)]),
        ]
    )
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    assert transport.pending_timelocked_commit(1, "hk-0") is True


def test_pending_timelocked_commit_matches_live_raw_account_id_shape():
    # async-substrate-interface 2.2.1 has returned AccountId32 from this storage
    # as ((b0, ..., b31),) in live production. Comparing str(row[0]) to
    # SS58 would silently miss our commit.
    validator_account = bytes(range(32))
    other_account = bytes(reversed(range(32)))
    substrate = FakeSubstrate(
        timelocked_rows=[
            (
                42,
                [
                    ((tuple(other_account),), 999, b"a", 1),
                    ((tuple(validator_account),), 1000, b"b", 2),
                ],
            )
        ]
    )
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    transport._hotkey = types.SimpleNamespace(
        ss58_address="hk-0", public_key=validator_account
    )
    assert transport.pending_timelocked_commit(1, "hk-0") is True


def test_pending_timelocked_commit_raw_account_without_decoder_is_unknown():
    substrate = FakeSubstrate(
        timelocked_rows=[(42, [((tuple(range(32)),), 1000, b"b", 2)])]
    )
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    with pytest.raises(TypeError, match="could not be decoded"):
        transport.pending_timelocked_commit(1, "hk-0")


def test_pending_probe_does_not_use_sdk_getter_or_derive_epoch_from_tempo():
    class ExactV105Subtensor(FakeSubtensor):
        def get_current_block(self):
            raise AssertionError("raw prefix scan pins substrate head directly")

        def tempo(self, netuid):
            raise AssertionError("raw prefix scan must not derive runtime epochs")

        def get_timelocked_weight_commits(self, netuid, mechid=0, block=None):
            raise AssertionError("the pinned SDK getter truncates query-map pagination")

    substrate = FakeSubstrate(
        timelocked_rows=[(999, [("hk-0", 999, "0xcommit", 123456)])]
    )
    sub = ExactV105Subtensor(commits=[], block=1000, tempo=100)
    assert (
        _real_transport_with(sub, substrate=substrate).pending_timelocked_commit(
            1, "hk-0"
        )
        is True
    )


def test_hotkey_in_timelocked_commits_liberal_shapes():
    # dict keyed by hotkey, flat list of hotkeys, list of (hotkey, ...) records, and
    # objects with a `.hotkey` — all recognized; the epoch key never collides.
    class _Rec:
        hotkey = "hk-0"

    assert _hotkey_in_timelocked_commits({"hk-0": [1]}, "hk-0") is True
    assert _hotkey_in_timelocked_commits({"hk-1": [1]}, "hk-0") is False
    assert _hotkey_in_timelocked_commits(["hk-0"], "hk-0") is True
    assert _hotkey_in_timelocked_commits([("hk-0", b"c", 1)], "hk-0") is True
    assert _hotkey_in_timelocked_commits([_Rec()], "hk-0") is True
    assert _hotkey_in_timelocked_commits([], "hk-0") is False


@pytest.mark.parametrize(
    "rows",
    [
        [object()],
        [(True, [])],
        [(1, object())],
        [(1, [object()])],
        [(-1, [])],
    ],
)
def test_pending_timelocked_commit_fails_closed_on_unknown_storage_shapes(rows):
    transport = _real_transport_with(
        FakeSubtensor(commits=[]), substrate=FakeSubstrate(timelocked_rows=rows)
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        transport.pending_timelocked_commit(1, "hk-0")


def test_pending_timelocked_commit_fails_closed_on_paging_error():
    class BrokenSubstrate(FakeSubstrate):
        def query_map(self, **kwargs):
            def rows():
                yield 1, []
                raise OSError("page two unavailable")

            return rows()

    transport = _real_transport_with(
        FakeSubtensor(commits=[]), substrate=BrokenSubstrate()
    )
    with pytest.raises(OSError, match="page two unavailable"):
        transport.pending_timelocked_commit(1, "hk-0")


# --------------------------------------------------------------------------------------
# pinned v10.5 SDK boundary contract
# --------------------------------------------------------------------------------------


def test_sdk_caught_transport_error_stays_ambiguous_but_rejections_do_not():
    socket_error = OSError("websocket closed after submit")
    ambiguous = _parse_chain_result(
        FakeExtrinsicResponse(False, "socket failed", error=socket_error)
    )
    assert ambiguous.transport_error is socket_error

    dispatch = _parse_chain_result(
        FakeExtrinsicResponse(
            False,
            "SettingWeightsTooFast",
            error={"name": "SettingWeightsTooFast"},
        )
    )
    assert dispatch.success is False
    assert dispatch.transport_error is None

    pool_rejection = _parse_chain_result(
        FakeExtrinsicResponse(
            False,
            "Priority is too low",
            error=RuntimeError("Priority is too low: (1 vs 1)"),
        )
    )
    assert pool_rejection.transport_error is None


async def test_view_dependent_pool_rejection_stays_definite_and_condemns_the_socket():
    # The same three answers at the adapter: the dispatch error and the pool
    # rejection are both definite (returned, never raised as ambiguous). Only the
    # pool rejection depends on which node answered, so only it reconnects.
    def adapter_answering(response):
        transport = FakeTransport(
            view=make_view(4), uid_map={"hk-0": 0}, set_result=response
        )
        replacement = FakeTransport(view=make_view(4), uid_map={"hk-0": 0})
        adapter = BittensorChainAdapter(
            BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
            transport=transport,
            connect_transport=lambda: replacement,
        )
        adapter.refresh()
        return adapter, replacement

    adapter, _ = adapter_answering(
        FakeExtrinsicResponse(
            False, "SettingWeightsTooFast", error={"name": "SettingWeightsTooFast"}
        )
    )
    dispatch = await adapter.set_weights({1: 1.0}, version_key=0)
    assert dispatch.success is False and "tempo" in dispatch.message
    assert not dispatch.message.startswith(POOL_REJECTION_PREFIX)
    assert adapter._condemned is False

    adapter, replacement = adapter_answering(
        FakeExtrinsicResponse(
            False,
            "Priority is too low",
            error=RuntimeError("Priority is too low: (1 vs 1)"),
        )
    )
    rejected = await adapter.set_weights({1: 1.0}, version_key=0)
    assert rejected.success is False and rejected.pending_reveal is False
    assert rejected.message == f"{POOL_REJECTION_PREFIX} priority_too_low: Priority is too low"
    assert adapter._condemned is True
    assert (await adapter.set_weights({1: 1.0}, version_key=0)).success is True
    assert len(replacement.set_calls) == 1 and adapter._condemned is False

    # The real transport raises what the SDK caught on a dead socket.
    adapter, _ = adapter_answering(OSError("websocket closed after submit"))
    with pytest.raises(OSError, match="set_weights transport failure"):
        await adapter.set_weights({1: 1.0}, version_key=0)
    assert adapter._condemned is True  # ambiguous: unchanged


@pytest.mark.parametrize(
    "message,kind",
    [
        ("Subtensor returned `SubstrateRequestException(Invalid Transaction)` error."
         " This means: `Transaction is outdated`.", "stale_nonce"),
        ("Subtensor returned: Transaction is stale", "stale_nonce"),
        ("Invalid Transaction: Transaction has a bad signature", "bad_proof"),
        ("Invalid Transaction: Transaction has an ancient birth block", "ancient_birth"),
        ("Priority is too low: (5 vs 5)", "priority_too_low"),
        ("Invalid Transaction: Inability to pay some fees", None),
        ("Unregistered hotkey", None),
    ],
)
async def test_pool_rejection_kinds_through_set_weights(message, kind):
    transport = FakeTransport(
        view=make_view(4), uid_map={"hk-0": 0}, set_result=(False, message)
    )
    adapter = make_adapter(transport)
    adapter.refresh()
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    assert result.success is False
    if kind is None:
        assert result.message == message and adapter._condemned is False
    else:
        assert result.message == f"{POOL_REJECTION_PREFIX} {kind}: {message}"
        assert adapter._condemned is True
    assert _classify_pool_rejection(message) == kind


async def test_view_dependent_rejection_of_a_commitment_reconnects_the_anchor_lane():
    main = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    outdated = FakeTransport(
        view=make_view(3), uid_map={"hk-0": 0},
        commit_result=(False, "Invalid Transaction: Transaction is outdated"),
    )
    fees = FakeTransport(
        view=make_view(3), uid_map={"hk-0": 0},
        commit_result=(False, "Invalid Transaction: Inability to pay some fees"),
    )
    transports = iter((outdated, fees))
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=main,
        connect_transport=lambda: next(transports),
    )
    with pytest.raises(OSError, match="Transaction is outdated"):
        await adapter.anchor_commitment(b"anchor")
    assert adapter._anchor_condemned is True
    with pytest.raises(OSError, match="Inability to pay"):
        await adapter.anchor_commitment(b"anchor")
    assert adapter._anchor_condemned is False  # the node answered; nothing to cure
    assert (outdated.commit_calls, fees.commit_calls) == (["anchor"], ["anchor"])


@pytest.mark.parametrize(
    "reason,condemned",
    [("Invalid Transaction: Transaction is outdated", True),
     ("Invalid Transaction: Inability to pay some fees", False)],
)
async def test_rejected_authority_send_is_raised_typed_and_never_repeated(reason, condemned):
    class RejectingSend(AuthorityAnchorTransport):
        def submit_authority_anchor(self, submission):
            self.submissions.append(dict(submission))
            raise AuthorityAnchorRejected(submission["extrinsic_hash"], 1010, reason)

    rejecting = RejectingSend()
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=FakeTransport(),
        connect_transport=lambda: rejecting,
    )
    prepared = await adapter.prepare_authority_anchor(b"anchor")
    with pytest.raises(AuthorityAnchorRejected) as rejected:
        await adapter.submit_authority_anchor(prepared)
    assert rejected.value.code == 1010 and rejected.value.reason == reason
    assert rejecting.submissions == [prepared]
    assert adapter._anchor_condemned is condemned


class SubstrateRequestException(Exception):
    """Name-alike of async_substrate_interface's pool-error exception."""


def test_already_imported_is_a_replayed_submit_not_a_rejection():
    # Production 2026-11-16/17: the substrate layer re-sent the same signed CRv4
    # commit, the node answered 1013 "Transaction Already Imported", and the first
    # copy was on chain at the reported block every time. That answer must take
    # the ambiguity/readback path, never settle the intent as chain_rejected.
    error = SubstrateRequestException("Transaction Already Imported")
    replayed = _parse_chain_result(
        FakeExtrinsicResponse(
            False,
            "Subtensor returned `SubstrateRequestException(Transaction Already"
            " Imported)` error.",
            error=error,
        )
    )
    assert replayed.success is False
    assert replayed.transport_error is error

    # Wrapper classes do not change what the pool said about these exact bytes.
    class ChainTransactionError(Exception):
        pass

    wrapped = ChainTransactionError("Transaction is already imported")
    assert (
        _parse_chain_result(
            FakeExtrinsicResponse(False, "already imported", error=wrapped)
        ).transport_error
        is wrapped
    )
    # It is not a view-dependent rejection either: it is not a rejection at all.
    assert _classify_pool_rejection("Transaction Already Imported") is None


async def test_already_imported_at_the_adapter_is_ambiguous_and_condemns_for_readback():
    # The real transport raises this answer (the test above); the fake does the same.
    error = SubstrateRequestException("Transaction Already Imported")
    transport = FakeTransport(view=make_view(4), uid_map={"hk-0": 0}, set_result=error)
    adapter = make_adapter(transport)
    adapter.refresh()
    with pytest.raises(OSError, match="set_weights transport failure") as raised:
        await adapter.set_weights({1: 1.0}, version_key=0)
    assert raised.value.__cause__ is error
    assert adapter._condemned is True  # the readback runs on a new socket


def test_real_transport_raises_already_imported_so_the_caller_reads_back():
    class WriteSdk:
        def set_weights(self, **kwargs):
            return FakeExtrinsicResponse(
                False,
                "Transaction Already Imported",
                error=SubstrateRequestException("Transaction Already Imported"),
            )

        def commit_reveal_enabled(self, *, netuid):
            return True

    transport = _real_transport_with(WriteSdk())
    with pytest.raises(SubstrateRequestException, match="Already Imported"):
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)


def test_real_transport_set_weights_disables_mev_and_preserves_error_boundary():
    class WriteSdk:
        def __init__(self, response):
            self.response = response
            self.calls = []

        def set_weights(self, **kwargs):
            self.calls.append(kwargs)
            return self.response

        def commit_reveal_enabled(self, *, netuid):
            return False

    socket_error = OSError("websocket closed")
    sdk = WriteSdk(FakeExtrinsicResponse(False, "lost", error=socket_error))
    transport = _real_transport_with(sdk)
    with pytest.raises(OSError, match="websocket closed"):
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert sdk.calls[-1]["mev_protection"] is False
    assert sdk.calls[-1]["raise_error"] is False
    assert sdk.calls[-1]["wait_for_inclusion"] is True
    assert sdk.calls[-1]["wait_for_finalization"] is True
    assert sdk.calls[-1]["wait_for_revealed_execution"] is True
    assert sdk.calls[-1]["commit_reveal_version"] == 4
    assert sdk.calls[-1]["max_attempts"] == 1
    assert sdk.calls[-1]["version_key"] == 12

    sdk.response = FakeExtrinsicResponse(
        False, "Unregistered hotkey", error={"name": "HotKeyNotRegisteredInSubNet"}
    )
    assert transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12
    ) == (False, "Unregistered hotkey", False)

    # Pinned v10.5 returns a default ExtrinsicResponse(False) with no message
    # or error when its internal rate-limit precheck skips the write loop. This
    # is narrowly normalized here; no extrinsic was attempted.
    sdk.response = FakeExtrinsicResponse(False)
    assert transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12
    ) == (
        False,
        "tempo gate: pinned SDK rate-limit precheck made no set_weights attempt",
        False,
    )


def test_real_transport_weight_proof_pins_all_storage_to_one_finalized_hash():
    class ScaleValue:
        def __init__(self, value):
            self.value = value

    class FinalizedStorage(FakeSubstrate):
        def __init__(self):
            super().__init__()
            self.queries = []

        def get_chain_finalised_head(self):
            return "0xfinalized-proof"

        def get_block_number(self, block_hash=None):
            assert block_hash == "0xfinalized-proof"
            return 1200

        def query(self, module, storage_function, params=None, block_hash=None):
            self.queries.append(
                (module, storage_function, list(params or []), block_hash)
            )
            if (module, storage_function) == ("Timestamp", "Now"):
                return ScaleValue(1_800_000_000_000)
            assert module == "SubtensorModule"
            if storage_function == "Uids":
                return ScaleValue(0)
            if storage_function == "Weights":
                return ScaleValue([(2, U16_MAX), (3, 32768)])
            if storage_function == "LastUpdate":
                return ScaleValue([1199])
            raise AssertionError(storage_function)

    substrate = FinalizedStorage()
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)

    report = transport.submitted_weights_at_finalized_head(1, "hk-0")

    # The proof names the finalized block it was read at and that block's own time.
    assert report == SubmittedWeights(
        weights={2: 65535.0, 3: 32768.0},
        block=1199,
        finalized_block=1200,
        finalized_time=datetime.fromtimestamp(1_800_000_000, tz=timezone.utc),
    )
    assert [call["block_hash"] for call in substrate.timelocked_calls] == [
        "0xfinalized-proof"
    ]
    assert substrate.queries == [
        ("SubtensorModule", "Uids", [1, "hk-0"], "0xfinalized-proof"),
        ("SubtensorModule", "Weights", [1, 0], "0xfinalized-proof"),
        ("SubtensorModule", "LastUpdate", [1], "0xfinalized-proof"),
        ("Timestamp", "Now", [], "0xfinalized-proof"),
    ]


@pytest.mark.parametrize("answer", [None, 0, True, "1800000000000", OSError("read failed")])
def test_undated_weight_proof_is_still_a_proof_but_carries_no_time(answer):
    # The date only adds evidence. An unreadable or malformed timestamp must not
    # fail the weight proof it belongs to; it just leaves the proof undated.
    class UndatedStorage(FakeSubstrate):
        def get_block_number(self, block_hash=None):
            return 1200

        def query(self, module, storage_function, params=None, block_hash=None):
            if (module, storage_function) == ("Timestamp", "Now"):
                if isinstance(answer, Exception):
                    raise answer
                return types.SimpleNamespace(value=answer)
            return {"Uids": 0, "Weights": [(2, U16_MAX)], "LastUpdate": [1199]}[
                storage_function
            ]

    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=UndatedStorage())
    report = transport.submitted_weights_at_finalized_head(1, "hk-0")
    assert report == SubmittedWeights(
        weights={2: 65535.0}, block=1199, finalized_block=1200, finalized_time=None
    )


@pytest.mark.parametrize("old_weights", [[], [(7, U16_MAX)]])
def test_reveal_at_best_head_cannot_expose_old_finalized_weights_as_denial(old_weights):
    class FinalityGapStorage(FakeSubstrate):
        def __init__(self):
            super().__init__()
            self.finality_caught_up = False
            self.finalized_reads = 0
            self.queries = []

        def get_chain_head(self):
            return "0xrevealed"

        def get_chain_finalised_head(self):
            self.finalized_reads += 1
            return "0xrevealed" if self.finality_caught_up else "0xpending"

        def get_block_number(self, block_hash=None):
            return 1200 if block_hash == "0xrevealed" else 1198

        def query_map(self, **kwargs):
            self.timelocked_calls.append(kwargs)
            if kwargs["block_hash"] == "0xpending":
                return iter([(40, [("hk-0", 1190, b"commit", 1)])])
            return iter([])

        def query(self, module, storage_function, params=None, block_hash=None):
            self.queries.append((storage_function, block_hash))
            if storage_function == "Uids":
                return 0
            if storage_function == "Weights":
                return [(2, U16_MAX)] if block_hash == "0xrevealed" else old_weights
            if storage_function == "LastUpdate":
                return [1200] if block_hash == "0xrevealed" else [1100]
            raise AssertionError(storage_function)

    substrate = FinalityGapStorage()
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    transport._hotkey = types.SimpleNamespace(ss58_address="hk-0")
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1), transport=transport
    )
    with pytest.raises(PendingWeightReveal, match="pending reveal"):
        adapter.submitted_weights("hk-0")
    assert substrate.queries == []
    assert substrate.finalized_reads == 1
    assert [call["block_hash"] for call in substrate.timelocked_calls] == ["0xpending"]
    substrate.finality_caught_up = True
    # This fake serves no timestamp: the proof names its block and stays undated.
    assert adapter.submitted_weights("hk-0") == SubmittedWeights(
        weights={2: float(U16_MAX)}, block=1200, finalized_block=1200
    )
    assert substrate.finalized_reads == 2
    assert [call["block_hash"] for call in substrate.timelocked_calls] == [
        "0xpending", "0xrevealed"
    ]
    assert substrate.queries == [
        ("Uids", "0xrevealed"), ("Weights", "0xrevealed"),
        ("LastUpdate", "0xrevealed"), ("Now", "0xrevealed"),
    ]


def test_changing_finalized_head_is_resolved_only_once_for_commit_and_vector_proof():
    class AdvancingFinalityStorage(FakeSubstrate):
        def __init__(self):
            super().__init__()
            self.head_reads = 0
            self.query_hashes = []

        def get_chain_finalised_head(self):
            self.head_reads += 1
            return f"0xfinal-{self.head_reads}"

        def get_block_number(self, block_hash=None):
            assert block_hash == "0xfinal-1"
            return 100

        def query(self, module, storage_function, params=None, block_hash=None):
            self.query_hashes.append(block_hash)
            return {
                "Uids": 0, "Weights": [(2, U16_MAX)], "LastUpdate": [99],
                "Now": 1_800_000_000_000,
            }[storage_function]

    substrate = AdvancingFinalityStorage()
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    report = transport.submitted_weights_at_finalized_head(1, "hk-0")
    assert (report.block, report.finalized_block) == (99, 100)
    assert report.finalized_time == datetime.fromtimestamp(1_800_000_000, tz=timezone.utc)
    assert substrate.head_reads == 1
    # Uids, Weights, LastUpdate and the block's own timestamp: one finalized hash.
    assert substrate.query_hashes == ["0xfinal-1"] * 4
    assert [call["block_hash"] for call in substrate.timelocked_calls] == ["0xfinal-1"]


def test_adapter_refuses_legacy_mixed_head_weight_readback():
    transport = FakeTransport()
    transport.submitted_weights_at_finalized_head = None
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1), transport=transport
    )
    with pytest.raises(ChainStateUnavailable, match="refusing mixed-head"):
        adapter.submitted_weights("hk-0")


def test_real_transport_historical_commitment_uses_exact_sdk_block_kwarg():
    class MetadataSdk:
        def __init__(self):
            self.value = "anchor-ascii"
            self.calls = []

        def get_commitment_metadata(self, *, netuid, hotkey_ss58, block=None):
            self.calls.append(
                {"netuid": netuid, "hotkey_ss58": hotkey_ss58, "block": block}
            )
            return self.value

    sdk = MetadataSdk()
    transport = _real_transport_with(sdk)
    archive_checks = []

    class ArchiveSubstrate:
        def get_block_hash(self, block_number):
            archive_checks.append(block_number)
            return "0xarchive"

    transport._substrate = ArchiveSubstrate()
    assert (
        transport.get_commitment(
            netuid=85, ss58="authority-hotkey", block_number=123456
        )
        == b"anchor-ascii"
    )
    sdk.value = {"block": 123456}
    assert (
        transport.get_commitment_block(
            netuid=85, ss58="authority-hotkey", block_number=123456
        )
        == 123456
    )
    assert sdk.calls == [
        {"netuid": 85, "hotkey_ss58": "authority-hotkey", "block": 123456},
        {"netuid": 85, "hotkey_ss58": "authority-hotkey", "block": 123456},
    ]
    assert archive_checks == [123456, 123456]


def test_real_transport_historical_commitment_refuses_pruned_head_fallback():
    class MetadataSdk:
        def get_commitment_metadata(self, *, netuid, hotkey_ss58, block=None):
            raise AssertionError("must not silently query head")

    class PrunedSubstrate:
        def get_block_hash(self, block_number):
            return None

    transport = _real_transport_with(MetadataSdk())
    transport._substrate = PrunedSubstrate()
    with pytest.raises(LookupError, match="requires archive state"):
        transport.get_commitment(
            netuid=85, ss58="authority-hotkey", block_number=123456
        )


def test_real_transport_commitment_usage_reads_both_storage_items_at_exact_hash():
    class ScaleValue:
        def __init__(self, value):
            self.value = value

    class CapacitySubstrate:
        def __init__(self):
            self.calls = []

        def get_block_hash(self, block_number):
            assert block_number == 123456
            return "0xarchive"

        def query(self, module, storage_function, params=None, block_hash=None):
            self.calls.append(
                (module, storage_function, list(params or []), block_hash)
            )
            if storage_function == "MaxSpace":
                return ScaleValue(3100)
            if storage_function == "UsedSpaceOf":
                return ScaleValue({"last_epoch": 42, "used_space": 777})
            raise AssertionError(storage_function)

    substrate = CapacitySubstrate()
    transport = _real_transport_with(FakeSubtensor(commits=[]))
    transport._substrate = substrate

    assert transport.commitment_usage(
        netuid=85, ss58="authority-hotkey", block_number=123456
    ) == _CommitmentUsageView(
        block=123456,
        max_space=3100,
        usage_epoch=42,
        used_space=777,
    )
    assert substrate.calls == [
        ("Commitments", "MaxSpace", [], "0xarchive"),
        (
            "Commitments",
            "UsedSpaceOf",
            [85, "authority-hotkey"],
            "0xarchive",
        ),
    ]


def test_real_transport_commitment_usage_accepts_only_none_as_missing_tracker():
    class ScaleValue:
        def __init__(self, value):
            self.value = value

    class CapacitySubstrate:
        def __init__(self, usage):
            self.usage = usage

        def get_block_hash(self, block_number):
            return "0xarchive"

        def query(self, module, storage_function, params=None, block_hash=None):
            return ScaleValue(3100 if storage_function == "MaxSpace" else self.usage)

    transport = _real_transport_with(FakeSubtensor(commits=[]))
    transport._substrate = CapacitySubstrate(None)
    assert transport.commitment_usage(
        netuid=85, ss58="authority-hotkey", block_number=9
    ) == _CommitmentUsageView(
        block=9,
        max_space=3100,
        usage_epoch=None,
        used_space=0,
    )

    for malformed in ({}, (), {"last_epoch": 1}, {"used_space": 1}, ""):
        transport._substrate = CapacitySubstrate(malformed)
        with pytest.raises(TypeError, match="UsageTracker"):
            transport.commitment_usage(
                netuid=85, ss58="authority-hotkey", block_number=9
            )


def test_real_transport_commitment_usage_fails_closed_without_archive_hash():
    class PrunedSubstrate:
        def get_block_hash(self, block_number):
            return None

        def query(self, **kwargs):
            raise AssertionError("must not silently query head")

    transport = _real_transport_with(FakeSubtensor(commits=[]))
    transport._substrate = PrunedSubstrate()
    with pytest.raises(LookupError, match="requires archive state"):
        transport.commitment_usage(
            netuid=85, ss58="authority-hotkey", block_number=123456
        )


def test_real_transport_block_time_uses_timestamp_at_exact_height():
    expected = datetime(2026, 8, 23, 12, 0, tzinfo=timezone.utc)

    class TimestampSdk:
        def __init__(self):
            self.calls = []

        def get_timestamp(self, *, block=None):
            self.calls.append(block)
            return expected

    class Substrate:
        def __init__(self):
            self.hashes = {99: "0xabc"}
            self.calls = []

        def get_block_hash(self, block_number):
            self.calls.append(block_number)
            return self.hashes.get(block_number)

    sdk = TimestampSdk()
    substrate = Substrate()
    transport = _real_transport_with(sdk)
    transport._substrate = substrate

    assert transport.block_time(99) == expected
    assert sdk.calls == [99]
    assert transport.block_time(100) is None
    assert sdk.calls == [99]  # a future/nonexistent block never reads Timestamp.Now
    assert substrate.calls == [99, 100]


def test_real_transport_finality_and_epoch_schedule_are_exactly_pinned() -> None:
    class Schedule:
        current_block = 333
        last_epoch_block = 333
        pending_epoch_at = 0
        subnet_epoch_index = 42
        tempo = 100
        blocks_since_last_step = 0

    class EpochSdk:
        def __init__(self):
            self.index_calls = []
            self.schedule_calls = []

        def get_subnet_epoch_index(self, *, netuid, block=None):
            self.index_calls.append((netuid, block))
            return 42

        def get_epoch_schedule_state(self, *, netuid, block=None):
            self.schedule_calls.append((netuid, block))
            return Schedule()

    class Substrate:
        def __init__(self):
            self.finalized_hash_calls = 0
            self.number_calls = []
            self.hash_calls = []

        def get_chain_finalised_head(self):
            self.finalized_hash_calls += 1
            return "0xfinal"

        def get_block_number(self, block_hash=None):
            self.number_calls.append(block_hash)
            return 350

        def get_block_hash(self, block_number):
            self.hash_calls.append(block_number)
            return "0xarchive" if block_number == 333 else None

    sdk = EpochSdk()
    substrate = Substrate()
    transport = _real_transport_with(sdk)
    transport._substrate = substrate

    assert transport.finalized_block() == 350
    assert transport.epoch_index(85, 333) == 42
    assert transport.epoch_schedule(85, 333) == EpochScheduleView(
        block=333,
        last_epoch_block=333,
        pending_epoch_at=0,
        subnet_epoch_index=42,
        tempo=100,
        blocks_since_last_step=0,
    )
    assert substrate.finalized_hash_calls == 1
    assert substrate.number_calls == ["0xfinal"]
    assert substrate.hash_calls == [333, 333]
    assert sdk.index_calls == [(85, 333)]
    assert sdk.schedule_calls == [(85, 333)]


def test_real_transport_epoch_reads_refuse_pruned_head_fallback() -> None:
    class EpochSdk:
        def get_subnet_epoch_index(self, *, netuid, block=None):
            raise AssertionError("must not silently query head")

    class PrunedSubstrate(FakeSubstrate):
        def get_block_hash(self, block_number):
            return None

    transport = _real_transport_with(EpochSdk())
    transport._substrate = PrunedSubstrate()
    with pytest.raises(LookupError, match="requires archive state"):
        transport.epoch_index(85, 333)


def test_real_transport_metagraph_pins_block_and_maps_registration_height(monkeypatch):
    import vidaio.chain.bittensor_adapter as module

    timeouts = []
    original_run = module._run_with_timeout

    def record_timeout(fn, seconds, name):
        timeouts.append((seconds, name))
        return original_run(fn, seconds, name)

    monkeypatch.setattr(module, "_run_with_timeout", record_timeout)
    class Axon:
        def __init__(self, ip, port):
            self.ip = ip
            self.port = port

    class Metagraph:
        n = 2
        block = 777
        hotkeys = ["hk-0", "hk-1"]
        coldkeys = ["ck-0", "ck-1"]
        axons = [Axon("10.0.0.1", 9101), Axon("10.0.0.2", 9102)]
        alpha_stake = [1.0, 2.0]
        emission = [0.1, 0.2]
        validator_permit = [True, False]
        last_update = [700, 701]
        block_at_registration = [600, 601]

    class MetagraphSdk:
        def __init__(self):
            self.calls = []

        def metagraph(self, netuid, *, lite=True, block=None):
            self.calls.append((netuid, lite, block))
            return Metagraph()

    sdk = MetagraphSdk()
    view = _real_transport_with(sdk).metagraph(85, block_number=777)
    assert sdk.calls == [(85, False, 777)]
    assert view.block == 777
    assert view.registration_block == [600, 601]
    assert view.axon_ips == ["10.0.0.1", "10.0.0.2"]
    assert view.axon_ports == [9101, 9102]
    assert timeouts == [(120.0, "metagraph_at_777")]
    _real_transport_with(sdk).metagraph(85)
    assert timeouts[-1] == (30.0, "metagraph")


class CompatibleV105Sdk:
    def set_weights(
        self,
        wallet,
        netuid,
        uids,
        weights,
        commit_reveal_version=4,
        max_attempts=5,
        version_key=0,
        *,
        mev_protection=False,
        raise_error=False,
        wait_for_inclusion=True,
        wait_for_finalization=True,
        wait_for_revealed_execution=True,
    ): ...

    def commit_reveal_enabled(self, netuid, block=None):
        return False

    def set_commitment(
        self,
        wallet,
        netuid,
        data,
        *,
        mev_protection=False,
        raise_error=False,
        wait_for_inclusion=True,
        wait_for_finalization=True,
        wait_for_revealed_execution=True,
    ): ...

    def metagraph(self, netuid, mechid=0, lite=True, block=None): ...

    def get_timelocked_weight_commits(self, netuid, mechid=0, block=None): ...

    def tx_rate_limit(self, block=None):
        return 0

    def get_timestamp(self, block=None): ...

    def get_commitment_metadata(self, netuid, hotkey_ss58, block=None): ...

    def get_epoch_schedule_state(self, netuid, block=None): ...

    def get_subnet_epoch_index(self, netuid, block=None): ...


def test_real_read_only_transport_never_invokes_wallet_loader(monkeypatch) -> None:
    sdk = CompatibleV105Sdk()
    sdk.substrate = FakeSubstrate()
    fake_bt = types.ModuleType("bittensor")
    connect_args = {}

    def subtensor(*, network, fallback_endpoints=None, archive_endpoints=None):
        connect_args.update(
            network=network,
            fallback_endpoints=fallback_endpoints,
            archive_endpoints=archive_endpoints,
        )
        return sdk

    fake_bt.Subtensor = subtensor
    monkeypatch.setitem(sys.modules, "bittensor", fake_bt)

    wallet_loads = 0

    def forbidden_wallet_load(self, config):  # type: ignore[no-untyped-def]
        nonlocal wallet_loads
        wallet_loads += 1
        raise AssertionError("read-only construction touched a signing key")

    monkeypatch.setattr(_RealSubtensorTransport, "_load_hotkey", forbidden_wallet_load)
    transport = _RealSubtensorTransport(
        BittensorAdapterConfig(
            read_only=True,
            validator_hotkey="",
            wallet_name="must-not-be-opened",
            wallet_hotkey="must-not-be-opened",
            wallet_path="/must/not/be/read",
            hotkey_seed_env="MUST_NOT_BE_READ",
            endpoint="wss://archive-a",
            fallback_endpoints=("wss://archive-b",),
        )
    )

    assert wallet_loads == 0
    assert connect_args == {
        "network": "wss://archive-a",
        "fallback_endpoints": ["wss://archive-b"],
        "archive_endpoints": ["wss://archive-b"],
    }
    assert transport._hotkey is None
    assert transport._wallet is None
    with pytest.raises(ReadOnlyChainError):
        transport.sign_hotkey(b"payload")
    with pytest.raises(ReadOnlyChainError):
        transport.signer_hotkey()
    with pytest.raises(ReadOnlyChainError):
        transport.set_weights(netuid=85, uids=[1], weights=[U16_MAX], version_key=12)
    with pytest.raises(ReadOnlyChainError):
        transport.set_commitment(netuid=85, payload="anchor")


def test_startup_sdk_contract_accepts_pinned_v105_shape():
    _real_transport_with(CompatibleV105Sdk())._validate_sdk_contract()


def test_startup_sdk_contract_requires_pinned_block_id_spelling():
    class LegacySubstrate(FakeSubstrate):
        def get_block_hash(self, block_number):
            return f"0x{block_number:064x}"

    transport = _real_transport_with(CompatibleV105Sdk())
    transport._substrate = LegacySubstrate()
    with pytest.raises(RuntimeError, match=r"get_block_hash lacks block_id"):
        transport._validate_sdk_contract()


def test_startup_sdk_contract_rejects_missing_mev_protection_kwarg():
    class IncompatibleSdk(CompatibleV105Sdk):
        def set_weights(
            self,
            wallet,
            netuid,
            uids,
            weights,
            version_key=0,
            *,
            raise_error=False,
            wait_for_inclusion=True,
            wait_for_finalization=True,
        ): ...

    with pytest.raises(RuntimeError, match="mev_protection"):
        _real_transport_with(IncompatibleSdk())._validate_sdk_contract()


# --------------------------------------------------------------------------------------
# factory + fail-fast on missing deps
# --------------------------------------------------------------------------------------


def test_factory_builds_the_bittensor_adapter_with_an_injected_fake_transport():
    # The factory path itself needs the real deps (raises NotConfiguredError here),
    # so constructing the adapter directly with a fake transport is how the
    # bittensor-mode adapter is exercised end to end without bittensor.
    t = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    adapter = make_adapter(t)
    from vidaio.chain import ChainAdapter, SubmittedWeightsReader

    assert isinstance(adapter, ChainAdapter)
    assert isinstance(adapter, SubmittedWeightsReader)


def test_read_only_factory_discards_all_wallet_configuration(monkeypatch) -> None:
    import vidaio.chain.bittensor_adapter as adapter_module

    captured: list[BittensorAdapterConfig] = []
    transport = FakeTransport(view=make_view(2))

    def connect(config: BittensorAdapterConfig):
        captured.append(config)
        return transport

    monkeypatch.setattr(adapter_module, "_connect_real_transport", connect)
    monkeypatch.delenv("MISSING_SEED_IS_FINE", raising=False)
    adapter = make_read_only_chain_adapter(
        {
            "chain": {
                "mode": "bittensor",
                "validator_hotkey": "configured-writer",
                "wallet_name": "configured-wallet",
                "wallet_hotkey": "configured-hotkey",
                "wallet_path": "/configured/wallet/path",
                "hotkey_seed_env": "MISSING_SEED_IS_FINE",
            }
        }
    )

    assert isinstance(adapter, BittensorReadOnlyChainAdapter)
    assert len(captured) == 1
    cfg = captured[0]
    assert cfg.read_only is True
    assert cfg.validator_hotkey == ""
    assert cfg.wallet_name == cfg.wallet_hotkey == cfg.wallet_path == ""
    assert cfg.hotkey_seed_env == ""
    adapter.refresh()
    assert len(adapter.neurons()) == 2


def test_factory_bittensor_mode_fails_fast_when_deps_absent(monkeypatch):
    # Simulate the base image explicitly: this remains deterministic even when a
    # developer has already installed the chain extra into the shared venv.
    monkeypatch.setitem(sys.modules, "bittensor", None)
    with pytest.raises(NotConfiguredError) as exc:
        make_chain_adapter({"chain": {"mode": "bittensor"}})
    assert ".[chain]" in str(exc.value)


_AUTHORITY_TXID = "0x65da3986eaecf046cb2c41673aed9d4e1e661730dc31c62f327df5d15933595d"

def _authority_submission(**changes):
    return {
        "extrinsic_hash": _AUTHORITY_TXID,
        "extrinsic_hex": "0x0102",
        "submit_block": 100,
        "submit_time": 1.0,
        "nonce": 17,
        "mortal_era": 128,
        **changes,
    }


def test_authority_prepare_signs_without_sending_and_decodes_actual_signed_era():
    class PreparingSubstrate(FakeSubstrate):
        def __init__(self):
            super().__init__()
            self.calls = []

        def get_block_number(self, block_hash=None):
            assert block_hash == "0xhead"
            return 100

        def compose_call(self, **kwargs):
            self.calls.append(("compose", kwargs))
            return "commitment-call"

        def create_signed_extrinsic(self, **kwargs):
            self.calls.append(("sign", kwargs))
            return types.SimpleNamespace(extrinsic_hash=bytes.fromhex(_AUTHORITY_TXID[2:]), data="0x0102")

        def create_scale_object(self, name, *, data):
            assert name == "Extrinsic" and data == "0x0102"
            # Deliberately differs from the requested period: expiry must use
            # the signed bytes, never a hard-coded or caller-supplied value.
            return types.SimpleNamespace(decode=lambda: {"era": (256, 40), "nonce": 17})

    substrate = PreparingSubstrate()
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    transport._hotkey = object()
    prepared = transport.prepare_authority_anchor(netuid=1, payload="anchor")
    assert prepared["mortal_era"] == 256
    assert prepared["nonce"] == 17
    assert prepared["extrinsic_hash"] == _AUTHORITY_TXID
    assert prepared["submit_block"] == 100
    assert substrate.calls[0] == ("compose", {
        "call_module": "Commitments", "call_function": "set_commitment",
        "call_params": {"netuid": 1, "info": {"fields": [[{"Raw6": b"anchor"}]]}},
    })
    assert substrate.calls[1] == ("sign", {
        "call": "commitment-call", "keypair": transport._hotkey, "era": {"period": 128},
    })


def _pool_error(code, message, data):
    return {"jsonrpc": "2.0", "error": {"code": code, "message": message, "data": data}, "id": 7}


@pytest.mark.parametrize(
    "answer,outcome",
    [
        ({"result": _AUTHORITY_TXID}, "acknowledged"),
        (TimeoutError("acknowledgement was lost after dispatch"), "lost"),
        # 1013: the node already holds these exact bytes, so the hash is acknowledged.
        (_pool_error(1013, "Transaction Already Imported", "Already Imported"), "acknowledged"),
        # 1010 / 1014: the node did not take the extrinsic. Known at once, never resent.
        (_pool_error(1010, "Invalid Transaction", "Transaction is outdated"),
         (1010, "stale_nonce", "Invalid Transaction: Transaction is outdated")),
        (_pool_error(1010, "Invalid Transaction", "Transaction has a bad signature"),
         (1010, "bad_proof", "Invalid Transaction: Transaction has a bad signature")),
        (_pool_error(1010, "Invalid Transaction", "Transaction has an ancient birth block"),
         (1010, "ancient_birth", "Invalid Transaction: Transaction has an ancient birth block")),
        (_pool_error(1014, "Priority is too low: (18446744073709551615 vs 18446744073709551615)",
                     "The transaction has too low priority to replace another transaction already in the pool."),
         (1014, "priority_too_low", None)),
        (_pool_error(1010, "Invalid Transaction", "Inability to pay some fees (e.g. account balance too low)"),
         (1010, None, None)),
        ({"error": "not a mapping"}, (None, None, "malformed error object")),
        ({"result": "0x" + "9" * 64}, "unacknowledged"),
        # 1012, verbatim from a node: seen for a lost nonce race AND for a re-send
        # after inclusion. Neither accepted nor rejected: confirm by hash.
        ({"jsonrpc": "2.0", "error": {"code": 1012, "message": "Transaction is temporarily banned"}, "id": 7},
         "banned"),
    ],
    ids=["ack", "lost-ack", "1013", "1010-outdated", "1010-bad-proof", "1010-ancient",
         "1014", "1010-fees", "malformed-error", "other-hash", "1012-banned"],
)
def test_authority_submit_bypasses_sdk_replay_and_never_waits_for_inclusion(answer, outcome):
    class OneShotSubstrate(FakeSubstrate):
        max_retries = 5
        retry_timeout = 60.0

        def __init__(self):
            super().__init__()
            self.requests = []

        def make_payload(self, name, method, params):
            return (name, method, params)

        def _make_rpc_request(self, payloads):
            self.requests.append(payloads)
            assert self.max_retries == 1
            assert self.retry_timeout == 30.0
            if isinstance(answer, Exception):
                raise answer
            # The REAL shape: the pinned library returns a bounded deque of
            # responses per request id, not a list. A list-only check here once
            # made every answer of the node unreadable.
            return {"rpc_request": deque([answer], maxlen=100)}

        def submit_extrinsic(self, *_args, **_kwargs):
            raise AssertionError("SDK subscription/replay entry point must not run")

        def rpc_request(self, *_args, **_kwargs):
            raise AssertionError("SDK failover/replay entry point must not run")

    substrate = OneShotSubstrate()
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    if outcome == "acknowledged":
        transport.submit_authority_anchor(_authority_submission())
    elif outcome == "lost":
        with pytest.raises(TimeoutError, match="acknowledgement was lost"):
            transport.submit_authority_anchor(_authority_submission())
    elif outcome == "banned":
        with pytest.raises(OSError, match="temporarily banned.*hash remains pending") as banned:
            transport.submit_authority_anchor(_authority_submission())
        assert not isinstance(banned.value, AuthorityAnchorRejected)
    elif outcome == "unacknowledged":
        with pytest.raises(OSError, match="did not acknowledge the signed hash") as other:
            transport.submit_authority_anchor(_authority_submission())
        assert not isinstance(other.value, AuthorityAnchorRejected)
    else:
        code, kind, reason = outcome
        with pytest.raises(AuthorityAnchorRejected) as rejected:
            transport.submit_authority_anchor(_authority_submission())
        assert isinstance(rejected.value, OSError)
        assert (rejected.value.code, rejected.value.kind) == (code, kind)
        assert rejected.value.extrinsic_hash == _AUTHORITY_TXID
        if reason is not None:
            assert rejected.value.reason == reason
        assert len(rejected.value.reason) <= 200  # bounded, whatever the node sent
        assert "never sent again" in str(rejected.value)
    # One send in every case: a rejection is not a reason to send again.
    assert substrate.requests == [[("rpc_request", "author_submitExtrinsic", ["0x0102"])]]
    assert substrate.max_retries == 5 and substrate.retry_timeout == 60.0


class AuthorityAnchorTransport(FakeTransport):
    def __init__(self, *, inclusion=101, finalized=101):
        super().__init__(block=max(finalized, inclusion or 0), finalized_block=finalized)
        self.inclusion = inclusion
        self.prepares = 0
        self.submissions = []
        self.searched = []

    def prepare_authority_anchor(self, *, netuid, payload):
        assert netuid == 1 and payload == "anchor"
        self.prepares += 1
        return _authority_submission()

    def submit_authority_anchor(self, submission):
        self.submissions.append(dict(submission))

    def authority_anchor_included(self, txid, block, finalized_only=False):
        self.searched.append((txid, block))
        assert txid == _AUTHORITY_TXID
        return block == self.inclusion


async def test_authority_confirmation_timeout_reconnects_same_hash_without_resubmitting():
    entered = threading.Event()
    release = threading.Event()

    class WedgedFinality(AuthorityAnchorTransport):
        def finalized_block(self):
            entered.set()
            release.wait(5)
            return 101

    main = FakeTransport()
    initial = WedgedFinality()
    replacement = AuthorityAnchorTransport()
    replacements = iter((initial, replacement))
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, rpc_timeout_seconds=0.025),
        transport=main, connect_transport=lambda: next(replacements),
    )
    try:
        prepared = await adapter.prepare_authority_anchor(b"anchor")
        await adapter.submit_authority_anchor(prepared)
        block = await adapter.confirm_authority_anchor(prepared, timeout_seconds=1)
        assert block == 101
        assert entered.is_set()
        assert initial.prepares == 1 and initial.submissions == [prepared]
        assert replacement.prepares == 0 and replacement.submissions == []
        assert {txid for txid, _ in replacement.searched} == {prepared["extrinsic_hash"]}
        assert initial.commit_calls == replacement.commit_calls == []
        assert main.closed == 0
    finally:
        release.set()


async def test_authority_existing_submission_confirms_on_fresh_adapter_without_any_submit():
    transport = AuthorityAnchorTransport()
    adapter = make_adapter(transport)
    assert await adapter.confirm_authority_anchor(_authority_submission()) == 101
    assert transport.prepares == 0 and transport.submissions == transport.commit_calls == []


async def test_authority_era_absence_requires_complete_finalized_scan_across_bounded_ticks():
    transport = AuthorityAnchorTransport(inclusion=None, finalized=107)
    adapter = make_adapter(transport)
    prepared = _authority_submission(mortal_era=4)
    for _ in range(2):
        with pytest.raises(AuthorityAnchorConfirmationPending, match="bounded batch"):
            await adapter.confirm_authority_anchor(prepared, search_blocks=3, confirmation_depth=2)
    with pytest.raises(AuthorityAnchorExpiredAbsent) as caught:
        await adapter.confirm_authority_anchor(prepared, search_blocks=3, confirmation_depth=2)
    assert caught.value.evidence == {
        "extrinsic_hash": prepared["extrinsic_hash"], "finalized_block": 107,
        "search_start": 100, "search_end": 106, "mortal_era": 4, "confirmation_depth": 2,
    }
    assert [block for _, block in transport.searched] == list(range(100, 107))
    assert transport.submissions == []


async def test_authority_search_batch_exhaustion_keeps_searching_for_later_inclusion():
    transport = AuthorityAnchorTransport(inclusion=105, finalized=105)
    adapter = make_adapter(transport)
    with pytest.raises(AuthorityAnchorConfirmationPending):
        await adapter.confirm_authority_anchor(_authority_submission(), search_blocks=3)
    assert await adapter.confirm_authority_anchor(_authority_submission(), search_blocks=3) == 105
    assert [block for _, block in transport.searched] == list(range(100, 106))
    assert transport.submissions == []


@pytest.mark.parametrize("era,finalized", [(None, 1000), (4, 106)])
async def test_authority_never_proves_expiry_without_decoded_era_and_head_past_horizon(era, finalized):
    transport = AuthorityAnchorTransport(inclusion=None, finalized=finalized)
    adapter = make_adapter(transport)
    with pytest.raises(AuthorityAnchorConfirmationPending):
        await adapter.confirm_authority_anchor(
            _authority_submission(mortal_era=era), search_blocks=10,
            confirmation_depth=2, timeout_seconds=0.03, poll_seconds=0.001,
        )
    assert transport.submissions == []


@pytest.mark.parametrize("changes", [
    {"extrinsic_hash": "committed"}, {"extrinsic_hex": "0x1"}, {"submit_block": True},
    {"submit_time": float("nan")}, {"nonce": -1}, {"mortal_era": 127},
])
async def test_authority_malformed_submission_never_reaches_transport(changes):
    transport = AuthorityAnchorTransport()
    adapter = make_adapter(transport)
    with pytest.raises(ValueError):
        await adapter.submit_authority_anchor(_authority_submission(**changes))
    assert transport.submissions == []


async def test_authority_signed_bytes_must_match_the_durable_hash():
    transport = AuthorityAnchorTransport()
    adapter = make_adapter(transport)
    with pytest.raises(ValueError, match="does not match the signed bytes"):
        await adapter.submit_authority_anchor(_authority_submission(extrinsic_hex="0x0103"))
    assert transport.submissions == []


def test_authority_submit_pinned_rpc_primitive_sends_once_even_when_receive_times_out():
    substrate_module = pytest.importorskip("async_substrate_interface.sync_substrate")
    errors = pytest.importorskip("async_substrate_interface.errors")

    class TimedOutSocket:
        def __init__(self):
            self.sent = []

        def send(self, data):
            self.sent.append(data)

        def recv(self, *, timeout, decode):
            assert timeout == 30.0 and decode is False
            raise TimeoutError("no acknowledgement")

    socket = TimedOutSocket()
    substrate = object.__new__(substrate_module.SubstrateInterface)
    substrate.max_retries = 5
    substrate.retry_timeout = 60.0
    substrate.log_raw_websockets = False
    substrate.connect = lambda **_kwargs: socket
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    with pytest.raises(errors.MaxRetriesExceeded):
        transport.submit_authority_anchor(_authority_submission())
    assert len(socket.sent) == 1
    assert 'author_submitExtrinsic' in socket.sent[0]
    assert 'author_submitAndWatchExtrinsic' not in socket.sent[0]
    assert substrate.max_retries == 5 and substrate.retry_timeout == 60.0


@pytest.mark.parametrize("included,successful", [(False, True), (True, True), (True, False)])
def test_authority_transport_requires_exact_hash_and_successful_execution(included, successful):
    class InclusionSubstrate(FakeSubstrate):
        def rpc_request(self, method, params):
            assert method == "chain_getBlockHash" and params == [101]
            return {"result": "0x" + f"{101:064x}"}

        def get_block_hash(self, block_id):
            raise AssertionError("best-chain hash cache cannot prove finality after a reorg")

        def get_extrinsics(self, *, block_hash):
            assert block_hash == "0x" + f"{101:064x}"
            hashes = [b"\xff" * 32]
            if included:
                hashes.append(bytes.fromhex(_AUTHORITY_TXID[2:]))
            return [types.SimpleNamespace(extrinsic_hash=value) for value in hashes]

        def retrieve_extrinsic_by_hash(self, block_hash, txid):
            assert included and txid == _AUTHORITY_TXID
            assert block_hash == "0x" + f"{101:064x}"
            return types.SimpleNamespace(is_success=successful)

    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=InclusionSubstrate())
    if included and not successful:
        with pytest.raises(RuntimeError, match="execution failed"):
            transport.authority_anchor_included(_AUTHORITY_TXID, 101)
    else:
        assert transport.authority_anchor_included(_AUTHORITY_TXID, 101) is included


async def test_authority_inclusion_waits_for_finality_without_any_submission():
    class LaggingFinality(AuthorityAnchorTransport):
        reads = 0

        def finalized_block(self):
            self.reads += 1
            return 100 if self.reads == 1 else 101

    transport = LaggingFinality()
    adapter = make_adapter(transport)
    assert await adapter.confirm_authority_anchor(_authority_submission(), poll_seconds=0.001) == 101
    assert transport.reads == 2
    assert transport.searched.count((_AUTHORITY_TXID, 101)) == 2
    assert transport.submissions == []


async def test_authority_missing_archive_block_cannot_be_skipped_in_expiry_proof():
    class UnreadableBlock(AuthorityAnchorTransport):
        failed = False

        def authority_anchor_included(self, txid, block, finalized_only=False):
            if block == 102 and not self.failed:
                self.failed = True
                raise LookupError("archive block unavailable")
            return super().authority_anchor_included(txid, block, finalized_only)

    transport = UnreadableBlock(inclusion=None, finalized=107)
    adapter = make_adapter(transport)
    prepared = _authority_submission(mortal_era=4)
    with pytest.raises(LookupError, match="archive block unavailable"):
        await adapter.confirm_authority_anchor(prepared, confirmation_depth=2)
    with pytest.raises(AuthorityAnchorExpiredAbsent):
        await adapter.confirm_authority_anchor(prepared, confirmation_depth=2)
    assert [block for _, block in transport.searched] == list(range(100, 107))
    assert transport.submissions == []


async def test_authority_sdk_retry_exhaustion_reconnects_before_read_only_confirmation_retry():
    class MaxRetriesExceeded(Exception):
        pass

    class BrokenFinality(AuthorityAnchorTransport):
        def finalized_block(self):
            raise MaxRetriesExceeded("pinned SDK converts socket timeout to retry exhaustion")

    broken = BrokenFinality()
    recovered = AuthorityAnchorTransport()
    replacements = iter((broken, recovered))
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=FakeTransport(), connect_transport=lambda: next(replacements),
    )
    assert await adapter.confirm_authority_anchor(_authority_submission()) == 101
    assert broken.closed == 1
    assert broken.submissions == recovered.submissions == []


def test_authority_finalized_proof_ignores_a_cached_orphan_hash():
    class ReorgSubstrate(FakeSubstrate):
        canonical = "0x" + "a" * 64

        def get_block_hash(self, block_id):
            return "0x" + "a" * 64  # SDK cache retains the orphan

        def rpc_request(self, method, params):
            assert method == "chain_getBlockHash" and params == [101]
            return {"result": self.canonical}

        def get_extrinsics(self, *, block_hash):
            if block_hash == "0x" + "a" * 64:
                return [types.SimpleNamespace(extrinsic_hash=bytes.fromhex(_AUTHORITY_TXID[2:]))]
            return []

        def retrieve_extrinsic_by_hash(self, block_hash, txid):
            return types.SimpleNamespace(is_success=True)

    substrate = ReorgSubstrate()
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    assert transport.authority_anchor_included(_AUTHORITY_TXID, 101, False) is True
    substrate.canonical = "0x" + "b" * 64
    assert transport.authority_anchor_included(_AUTHORITY_TXID, 101, True) is False


@pytest.mark.parametrize("change_during", ["head", "hash", "extrinsics", "receipt"])
def test_authority_endpoint_switch_cannot_supply_finalized_inclusion_or_absence(change_during):
    class SwitchingSubstrate(FakeSubstrate):
        ws = object()
        url = "wss://original"

        def switch(self, phase):
            if phase == change_during:
                self.ws = object()
                self.url = "wss://replacement"

        def get_chain_finalised_head(self):
            self.switch("head")
            return super().get_chain_finalised_head()

        def rpc_request(self, method, params):
            self.switch("hash")
            return {"result": "0x" + "b" * 64}

        def get_extrinsics(self, *, block_hash):
            self.switch("extrinsics")
            return [types.SimpleNamespace(extrinsic_hash=bytes.fromhex(_AUTHORITY_TXID[2:]))]

        def retrieve_extrinsic_by_hash(self, block_hash, txid):
            self.switch("receipt")
            return types.SimpleNamespace(is_success=True)

    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=SwitchingSubstrate())
    with pytest.raises(ChainStateUnavailable, match="endpoint changed"):
        transport.authority_anchor_included(_AUTHORITY_TXID, 101, True)


def test_authority_finalized_search_does_not_borrow_height_from_previous_endpoint():
    class LaggingSubstrate(FakeSubstrate):
        def get_block_number(self, block_hash=None):
            return 100

        def rpc_request(self, *_args, **_kwargs):
            raise AssertionError("lagging endpoint cannot contribute block 101 absence")

    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=LaggingSubstrate())
    with pytest.raises(ChainStateUnavailable, match="not finalized on this endpoint"):
        transport.authority_anchor_included(_AUTHORITY_TXID, 101, True)


def test_authority_archive_receipt_pins_payload_and_inclusion_to_fresh_finalized_hash():
    payload = b"vidaio.epoch.anchor.v1:1:3:" + b"d" * 64

    class ArchiveSubstrate(FakeSubstrate):
        def get_block_hash(self, block_id):
            raise AssertionError("mutable SDK hash cache must not be consulted")

        def rpc_request(self, method, params):
            assert method == "chain_getBlockHash" and params == [101]
            return {"result": "0x" + "b" * 64}

        def query(self, **kwargs):
            assert kwargs == {
                "module": "Commitments", "storage_function": "CommitmentOf",
                "params": [1, "hk-0"], "block_hash": "0x" + "b" * 64,
            }
            return types.SimpleNamespace(value={
                "block": 101, "info": {"fields": [{f"Raw{len(payload)}": "0x" + payload.hex()}]},
            })

    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=ArchiveSubstrate())
    record = transport.get_authority_anchor_record(netuid=1, ss58="hk-0", block_number=101)
    assert record.payload == payload and record.block == 101


@pytest.mark.parametrize("recorded_block,expected", [(101, "d" * 64), (100, None)])
def test_authority_archive_reader_requires_exact_record_inclusion_block(recorded_block, expected):
    from vidaio.chain.adapter import ChainCommitmentRecord

    class ArchiveTransport(AuthorityAnchorTransport):
        def get_authority_anchor_record(self, **kwargs):
            assert kwargs == {"netuid": 1, "ss58": "hk-0", "block_number": 101}
            return ChainCommitmentRecord(
                payload=b"vidaio.epoch.anchor.v1:1:3:" + b"d" * 64, block=recorded_block,
            )

    adapter = make_adapter(ArchiveTransport())
    assert adapter.read_authority_anchor_at(
        netuid=1, epoch_id=3, domain="vidaio.epoch.anchor.v1", block_number=101,
    ) == expected


# --------------------------------------------------------------------------------------
# Stale chain view: a signer refusal is a definite no-write, never an ambiguous attempt.
# --------------------------------------------------------------------------------------


def _stale_view(reason: str = "best_head_stale") -> ChainViewStale:
    return ChainViewStale(
        reason,
        "best head 9012345 is 312.4s old (limit 60s)",
        {"best_block": 9012345, "best_head_age_seconds": 312.4},
    )


def _chain_view(*, best_age: float = 6.0, finalized_age: float = 42.0) -> ChainView:
    now = 1_800_000_000.0
    return ChainView(
        best_hash="0x" + "a" * 64,
        best_block=1000,
        best_time=now - best_age,
        finalized_hash="0x" + "f" * 64,
        finalized_block=997,
        finalized_time=now - finalized_age,
        observed_at=now,
    )


def test_signer_refusal_is_never_an_ambiguous_transport_error():
    # Unknown exception classes bias to ambiguity; a refusal must not, or a write
    # that was never made leaves a pending intent nothing can settle.
    for refusal in (
        _stale_view(),
        NonceViewIncoherent("nonce_incoherent", "nonce went down"),
        ChainViewStale("view_unreadable", "could not be read: OSError: socket closed"),
    ):
        assert _is_ambiguous_transport_error(refusal) is False
        outcome = _parse_chain_result(
            FakeExtrinsicResponse(False, "refused before signing", error=refusal)
        )
        assert outcome.success is False
        assert outcome.transport_error is None


def test_real_transport_raises_a_signer_refusal_typed_from_both_sdk_writers():
    refusal = _stale_view()

    class WriteSdk:
        def set_weights(self, **kwargs):
            # raise_error=False: the SDK catches the refusal and stores it.
            return FakeExtrinsicResponse(False, "refused", error=refusal)

        def commit_reveal_enabled(self, *, netuid):
            return True

        def set_commitment(self, **kwargs):
            return FakeExtrinsicResponse(False, "refused", error=refusal)

    transport = _real_transport_with(WriteSdk())
    with pytest.raises(ChainViewStale) as caught:
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert caught.value is refusal
    with pytest.raises(ChainViewStale) as caught:
        transport.set_commitment(netuid=1, payload="anchor")
    assert caught.value is refusal


async def test_stale_view_at_set_weights_is_a_definite_no_write_and_condemns_the_socket():
    stale = FakeTransport(view=make_view(4), uid_map={"hk-0": 0}, set_result=_stale_view())
    replacement = FakeTransport(view=make_view(4), uid_map={"hk-0": 0})
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(
            validator_hotkey="hk-0", netuid=1, weight_readback_delay_seconds=0.0
        ),
        transport=stale,
        connect_transport=lambda: replacement,
    )
    adapter.refresh()
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    # Returned, not raised: an OSError here is what the weight-setter records as an
    # ambiguous attempt.
    assert result.success is False and result.pending_reveal is False
    assert result.message == (
        f"{STALE_CHAIN_VIEW_PREFIX} best head 9012345 is 312.4s old (limit 60s)"
    )
    assert result.submitted == {}
    assert len(stale.set_calls) == 1
    assert adapter._condemned is True
    # The next call opens a new socket, which may reach a current node.
    again = await adapter.set_weights({1: 1.0}, version_key=0)
    assert again.success is True
    assert len(stale.set_calls) == 1 and len(replacement.set_calls) == 1
    assert adapter._condemned is False


async def test_stale_view_at_a_commitment_stays_typed_and_reconnects_the_anchor_lane():
    main = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    stale = FakeTransport(view=make_view(3), uid_map={"hk-0": 0}, commit_result=_stale_view())
    replacement = FakeTransport(view=make_view(3), uid_map={"hk-0": 0})
    transports = iter((stale, replacement))
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=main,
        connect_transport=lambda: next(transports),
    )
    with pytest.raises(ChainViewStale, match="312.4s old") as caught:
        await adapter.anchor_commitment(b"anchor")
    # Not rewrapped as "transport failure": callers can tell nothing was sent.
    assert "transport failure" not in str(caught.value)
    assert adapter._anchor_condemned is True
    assert await adapter.anchor_commitment(b"anchor") == "0xdeadbeef"
    assert replacement.commit_calls == ["anchor"]
    assert main.commit_calls == []


async def test_stale_view_at_authority_prepare_stays_typed_and_reconnects():
    class StalePrepare(AuthorityAnchorTransport):
        def prepare_authority_anchor(self, *, netuid, payload):
            self.prepares += 1
            raise _stale_view("finalized_head_stale")

    stale = StalePrepare()
    replacement = AuthorityAnchorTransport()
    transports = iter((stale, replacement))
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=FakeTransport(),
        connect_transport=lambda: next(transports),
    )
    with pytest.raises(ChainViewStale) as caught:
        await adapter.prepare_authority_anchor(b"anchor")
    assert caught.value.reason == "finalized_head_stale"
    assert stale.submissions == [] and adapter._anchor_condemned is True
    prepared = await adapter.prepare_authority_anchor(b"anchor")
    assert prepared["extrinsic_hash"] == _AUTHORITY_TXID
    assert (stale.prepares, replacement.prepares) == (1, 1)


class _DatedTransport(FakeTransport):
    def __init__(self, view: ChainView | BaseException, **kwargs):
        super().__init__(**kwargs)
        self.view_result = view
        self.view_reads = 0

    def chain_view(self):
        self.view_reads += 1
        if isinstance(self.view_result, BaseException):
            raise self.view_result
        return self.view_result


def test_chain_view_seam_reads_now_and_holds_on_a_stale_or_undated_head():
    transport = _DatedTransport(_chain_view())
    adapter = make_adapter(transport)
    assert adapter.require_fresh_chain_view() is transport.view_result
    assert adapter.chain_view().as_fields() == {
        "best_block": 1000, "best_head_age_seconds": 6.0,
        "finalized_block": 997, "finalized_head_age_seconds": 42.0,
    }
    assert transport.view_reads == 2 and adapter._condemned is False

    transport.view_result = _chain_view(best_age=61.0)
    with pytest.raises(ChainViewStale, match=r"61.0s old \(limit 60s\)") as caught:
        adapter.require_fresh_chain_view()
    assert caught.value.reason == "best_head_stale"
    assert adapter._condemned is True  # the next call reconnects
    # A caller that checks every few seconds must not reconnect every few seconds:
    # the socket is replaced at most once a minute while the view stays stale.
    adapter._condemned = False
    with pytest.raises(ChainViewStale):
        adapter.require_fresh_chain_view()
    assert adapter._condemned is False
    adapter._stale_view_reconnects["main"] -= 60.0
    with pytest.raises(ChainViewStale):
        adapter.require_fresh_chain_view()
    assert adapter._condemned is True

    adapter = make_adapter(
        _DatedTransport(_chain_view(finalized_age=400.0)),
        max_best_head_age_seconds=120.0,
        max_finalized_head_age_seconds=600.0,
    )
    adapter.require_fresh_chain_view()  # the limits are the configured ones

    unreadable = ChainViewStale("view_unreadable", "could not be read: UnknownBlock")
    adapter = make_adapter(_DatedTransport(unreadable))
    with pytest.raises(ChainViewStale) as caught:
        adapter.require_fresh_chain_view()
    assert caught.value is unreadable

    adapter = make_adapter(_DatedTransport(RuntimeError("socket closed")))
    with pytest.raises(ChainStateUnavailable, match="cannot read a dated chain view"):
        adapter.chain_view()

    # A transport that cannot date its heads is UNKNOWN, never assumed recent.
    adapter = make_adapter(FakeTransport())
    with pytest.raises(ChainStateUnavailable, match="cannot date the chain head"):
        adapter.require_fresh_chain_view()


@pytest.mark.parametrize(
    "limits",
    [
        {"max_best_head_age_seconds": 23.0},
        {"max_best_head_age_seconds": 241.0, "max_finalized_head_age_seconds": 300.0},
        {"max_best_head_age_seconds": 120.0, "max_finalized_head_age_seconds": 100.0},
    ],
)
def test_adapter_config_rejects_head_age_limits_that_break_the_guard(limits):
    with pytest.raises(ValueError, match="head_age_seconds"):
        BittensorAdapterConfig(validator_hotkey="hk-0", **limits)


def test_head_age_limits_default_and_reach_the_adapter_from_chain_config():
    from vidaio.chain import ChainConfig
    from vidaio.chain.factory import _bittensor_adapter_config

    defaults = _bittensor_adapter_config(ChainConfig(mode="bittensor", validator_hotkey="hk"))
    assert defaults.max_best_head_age_seconds == 60.0
    assert defaults.max_finalized_head_age_seconds == 150.0
    tuned = _bittensor_adapter_config(
        ChainConfig(
            mode="bittensor", validator_hotkey="hk",
            max_best_head_age_seconds=90, max_finalized_head_age_seconds=240,
        )
    )
    policy = tuned.signing_policy()
    assert (policy.max_best_head_age_seconds, policy.max_finalized_head_age_seconds) == (90.0, 240.0)
    with pytest.raises(ValueError, match="must not be below"):
        ChainConfig(max_best_head_age_seconds=120, max_finalized_head_age_seconds=100)


class _GuardedSubstrate(FakeSubstrate):
    """Heads, timestamps and one account's nonce, for the installed guard."""

    HEAD, FINAL, LAGGING = "0x" + "a" * 64, "0x" + "f" * 64, "0x" + "1" * 64
    NOW = 1_800_000_000.0

    def __init__(self, *, best_age=6.0, nonce=17, pool_index=17, lagging_head=None):
        super().__init__()
        self.best_age, self.nonce, self.pool_index = best_age, nonce, pool_index
        self.lagging_head = lagging_head
        self.calls = []

    def get_chain_head(self):
        # Once something is signed, the next (unpinned) head read is answered by a
        # node that is behind, when the test asks for one.
        if self.calls and self.lagging_head is not None:
            return self.LAGGING
        return self.HEAD

    def get_chain_finalised_head(self):
        return self.FINAL

    def get_block_number(self, block_hash=None):
        return {self.HEAD: 1000, self.FINAL: 997, self.LAGGING: self.lagging_head}[
            block_hash
        ]

    def get_block_hash(self, block_id):
        # As the pinned library does: a height whose hash it has resolved is
        # answered from its own memory.
        return {1000: self.HEAD, 997: self.FINAL}.get(block_id, f"0x{block_id:064x}")

    def query(self, module, storage_function, params=None, block_hash=None):
        if (module, storage_function) == ("Timestamp", "Now"):
            age = self.best_age + (0.0 if block_hash == self.HEAD else 36.0)
            return types.SimpleNamespace(value=int((self.NOW - age) * 1000))
        assert (module, storage_function, params) == ("System", "Account", ["hk-0"])
        return types.SimpleNamespace(value={"nonce": self.nonce})

    def get_account_next_index(self, account_address):
        return self.pool_index

    def compose_call(self, **kwargs):
        return "commitment-call"

    def create_signed_extrinsic(
        self, call, keypair, era=None, nonce=None, tip=0, tip_asset_id=None, signature=None
    ):
        self.calls.append({"era": era, "nonce": nonce})
        return types.SimpleNamespace(
            extrinsic_hash=bytes.fromhex(_AUTHORITY_TXID[2:]), data="0x0102"
        )

    def create_scale_object(self, name, *, data):
        return types.SimpleNamespace(decode=lambda: {"era": (128, 40), "nonce": 17})


def _guarded_transport(substrate):
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    transport._hotkey = types.SimpleNamespace(ss58_address="hk-0")
    transport._log = logging.getLogger("test.transport")
    transport._signing_guard = install_signing_guards(
        substrate,
        policy=transport._config.signing_policy(),
        clock=lambda: _GuardedSubstrate.NOW,
        log=transport._log,
    )
    return transport


def test_authority_prepare_signs_from_the_verified_view_and_records_it():
    substrate = _GuardedSubstrate(nonce=17, pool_index=15, lagging_head=990)
    transport = _guarded_transport(substrate)
    prepared = transport.prepare_authority_anchor(netuid=1, payload="anchor")
    # State nonce over a lagging pool index; era counted from the verified finalized head.
    assert substrate.calls == [{"era": {"period": 128, "current": 997}, "nonce": 17}]
    view = prepared["signing_view"]
    assert (view["best_block"], view["finalized_block"]) == (1000, 997)
    assert (view["state_nonce_best"], view["pool_index"], view["nonce"]) == (17, 15, 17)
    # The unpinned head read after signing was answered by a node ten blocks behind:
    # the dispatch-deadline check and the expiry search never start below the
    # verified head.
    assert prepared["submit_block"] == 1000
    assert prepared["extrinsic_hash"] == _AUTHORITY_TXID


def test_authority_prepare_on_a_stale_view_signs_nothing():
    substrate = _GuardedSubstrate(best_age=7200.0)
    transport = _guarded_transport(substrate)
    with pytest.raises(ChainViewStale, match="7200.0s old") as caught:
        transport.prepare_authority_anchor(netuid=1, payload="anchor")
    assert caught.value.reason == "best_head_stale"
    assert substrate.calls == []
    assert transport._signing_guard.refusals == 1


def test_real_transport_chain_view_dates_both_heads_without_reading_a_nonce():
    substrate = _GuardedSubstrate()
    substrate.get_account_next_index = lambda address: pytest.fail("no nonce read")
    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=substrate)
    view = transport.chain_view()
    assert (view.best_block, view.finalized_block) == (1000, 997)
    assert view.finalized_time == pytest.approx(_GuardedSubstrate.NOW - 42.0)


def test_startup_sdk_contract_requires_the_signer_seam_on_writable_transports_only():
    class NoNonceArgument(FakeSubstrate):
        def create_signed_extrinsic(self, call, keypair, era=None):
            raise AssertionError("never called")

    transport = _real_transport_with(CompatibleV105Sdk(), substrate=NoNonceArgument())
    with pytest.raises(RuntimeError, match=r"create_signed_extrinsic lacks nonce"):
        transport._validate_sdk_contract()
    transport._config = BittensorAdapterConfig(read_only=True, netuid=1)
    transport._validate_sdk_contract()  # a reader signs nothing


def test_startup_sdk_contract_reads_through_the_failover_substrate_wrappers():
    """With fallback endpoints the SDK's substrate hides every method's parameters."""
    from functools import partial

    class Failover(FakeSubstrate):
        def __init__(self):
            super().__init__()
            names = [
                "get_chain_head", "get_chain_finalised_head", "get_block_number",
                "get_block_hash", "query", "query_map", "get_account_next_index",
                "create_signed_extrinsic",
            ]
            self._original_methods = {name: getattr(self, name) for name in names}
            for name in names:
                setattr(self, name, partial(self._retry, name))

        def _retry(self, method_name, *args, **kwargs):
            return self._original_methods[method_name](*args, **kwargs)

    transport = _real_transport_with(CompatibleV105Sdk(), substrate=Failover())
    transport._validate_sdk_contract()

    class LegacyFailover(Failover):
        def get_block_hash(self, block_number):
            return f"0x{block_number:064x}"

    transport._substrate = LegacyFailover()
    with pytest.raises(RuntimeError, match=r"get_block_hash lacks block_id"):
        transport._validate_sdk_contract()


# --------------------------------------------------------------------------------------
# Handshake credentials: installed before the first dial, never silently unsent.
# --------------------------------------------------------------------------------------

_KEYED = "wss://rpc.example.org:443"
_KEYED_AUTH = {_KEYED: {"secret_env": "CHAIN_RPC_KEY"}}


def _connecting_transport(config, *, subtensor):
    import vidaio.chain.bittensor_adapter as module

    transport = object.__new__(_RealSubtensorTransport)
    transport._config = config
    transport._log = logging.getLogger("test.transport")
    transport._endpoint_auth = None
    transport._bt = types.SimpleNamespace(Subtensor=subtensor)
    return transport, module


def test_connect_installs_the_header_hook_before_dialing_and_passes_readers_too(monkeypatch):
    events = []

    def subtensor(*, network, fallback_endpoints=None, archive_endpoints=None):
        events.append(("dial", network))
        return "sdk"

    monkeypatch.setenv("CHAIN_RPC_KEY", "k3y-7f2c9d41b6a84e0f9c1d")
    for read_only in (False, True):
        config = BittensorAdapterConfig(
            validator_hotkey="" if read_only else "hk-0", endpoint=_KEYED,
            endpoint_auth=_KEYED_AUTH, read_only=read_only,
        )
        transport, module = _connecting_transport(config, subtensor=subtensor)
        monkeypatch.setattr(
            module, "install_handshake_headers",
            lambda table: events.append(("install", repr(table))) or table,
        )
        assert transport._connect_with_retry(_KEYED) == "sdk"
        assert transport._endpoint_auth is not None
    assert events == [
        ("install", "EndpointAuthTable(wss://rpc.example.org:443)"), ("dial", _KEYED),
    ] * 2


def test_connect_without_credentials_never_touches_the_library_seam(monkeypatch):
    config = BittensorAdapterConfig(validator_hotkey="hk-0", endpoint=_KEYED)
    transport, module = _connecting_transport(config, subtensor=lambda **kwargs: "sdk")
    monkeypatch.setattr(
        module, "install_handshake_headers",
        lambda table: pytest.fail("no credential is configured"),
    )
    assert transport._connect_with_retry(_KEYED) == "sdk"
    assert transport._endpoint_auth is None


def test_library_that_cannot_send_the_header_is_not_retried_and_never_dialed(monkeypatch):
    from vidaio.chain.endpoint_auth import EndpointAuthError

    config = BittensorAdapterConfig(
        validator_hotkey="hk-0", endpoint=_KEYED, endpoint_auth=_KEYED_AUTH
    )
    transport, module = _connecting_transport(
        config, subtensor=lambda **kwargs: pytest.fail("dialed without the credential")
    )

    def refuse(table):
        raise EndpointAuthError("refusing to connect: the connect seam moved")

    monkeypatch.setattr(module, "install_handshake_headers", refuse)
    monkeypatch.setattr(module.time, "sleep", lambda _: pytest.fail("a refusal is not retried"))
    with pytest.raises(EndpointAuthError, match="refusing to connect"):
        transport._connect_with_retry(_KEYED)


def test_socket_opened_without_its_configured_header_is_closed_and_refused():
    from vidaio.chain.endpoint_auth import EndpointAuthError, EndpointAuthTable

    config = BittensorAdapterConfig(
        validator_hotkey="hk-0", endpoint=_KEYED,
        fallback_endpoints=("wss://archive.example.net:443",), endpoint_auth=_KEYED_AUTH,
    )
    closed = []
    transport = object.__new__(_RealSubtensorTransport)
    transport._config = config
    transport._subtensor = types.SimpleNamespace(close=lambda: closed.append(True))
    transport._substrate = types.SimpleNamespace(url=_KEYED)
    transport._endpoint_auth = config.endpoint_auth_table()  # nothing recorded as sent
    assert transport.handshake_header_status() == {
        "header_configured": True, "header_sent": False,
    }
    with pytest.raises(EndpointAuthError, match="no handshake header was sent"):
        transport._require_handshake_header_sent()
    assert closed == [True]

    transport._endpoint_auth.note_sent(_KEYED)
    transport._require_handshake_header_sent()
    assert transport.handshake_header_status() == {
        "header_configured": True, "header_sent": True,
    }
    # The library fell over to a fallback with no entry: nothing is owed to it.
    transport._substrate = types.SimpleNamespace(url="wss://archive.example.net:443")
    transport._require_handshake_header_sent()
    assert transport.handshake_header_status() == {
        "header_configured": False, "header_sent": False,
    }
    assert isinstance(transport._endpoint_auth, EndpointAuthTable)


def test_adapter_reports_two_booleans_and_nothing_else_about_its_credential():
    class Keyed(FakeTransport):
        def handshake_header_status(self):
            return {"header_configured": True, "header_sent": True, "value": "never"}

    assert make_adapter(Keyed()).endpoint_auth_status() == {
        "header_configured": True, "header_sent": True,
    }
    plain = make_adapter(FakeTransport())
    assert plain.endpoint_auth_status() == {"header_configured": False, "header_sent": False}


# --------------------------------------------------------------------------------------
# A write that signed nothing cannot have sent anything: never an ambiguous attempt.
# --------------------------------------------------------------------------------------


class _CountingSdk:
    """An SDK whose write fails either before or after it signs."""

    def __init__(self, guard, *, sign_first: bool, probe_error=None, raises=False):
        self.guard, self.sign_first = guard, sign_first
        self.probe_error, self.raises = probe_error, raises

    def commit_reveal_enabled(self, *, netuid):
        if self.probe_error is not None:
            raise self.probe_error
        return True

    def _write(self):
        if self.sign_first:
            self.guard.signatures += 1  # the extrinsic was signed, then the socket died
        error = OSError("websocket closed")
        if self.raises:
            raise error
        return FakeExtrinsicResponse(False, "lost", error=error)

    def set_weights(self, **kwargs):
        return self._write()

    def set_commitment(self, **kwargs):
        return self._write()


def _counting_transport(**sdk):
    guard = types.SimpleNamespace(signatures=3)
    transport = _real_transport_with(_CountingSdk(guard, **sdk))
    transport._signing_guard = guard
    return transport


@pytest.mark.parametrize(
    "sdk",
    [
        {"sign_first": False},  # a read the SDK makes before it signs failed
        {"sign_first": False, "raises": True},
        {"sign_first": False, "probe_error": OSError("probe socket closed")},
    ],
)
def test_write_that_failed_before_signing_is_a_typed_no_write(sdk):
    transport = _counting_transport(**sdk)
    with pytest.raises(NothingSigned, match="nothing was sent") as caught:
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert caught.value.reason == "failed_before_signing"
    assert isinstance(caught.value.__cause__, OSError)
    assert _is_ambiguous_transport_error(caught.value) is False
    if "probe_error" not in sdk:
        with pytest.raises(NothingSigned):
            transport.set_commitment(netuid=1, payload="anchor")


@pytest.mark.parametrize("raises", [False, True])
def test_write_that_failed_after_signing_stays_ambiguous(raises):
    transport = _counting_transport(sign_first=True, raises=raises)
    with pytest.raises(OSError, match="websocket closed") as caught:
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert not isinstance(caught.value, ChainViewStale)
    with pytest.raises(OSError, match="websocket closed") as caught:
        transport.set_commitment(netuid=1, payload="anchor")
    assert not isinstance(caught.value, ChainViewStale)


async def test_no_write_from_the_transport_is_returned_as_a_definite_result():
    failure = NothingSigned("failed_before_signing", "the write failed before any "
                            "extrinsic was signed, so nothing was sent: OSError: closed")
    transport = FakeTransport(view=make_view(4), uid_map={"hk-0": 0}, set_result=failure)
    adapter = make_adapter(transport)
    adapter.refresh()
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    assert result.success is False
    # Its own label: a write that failed before signing is not a stale endpoint.
    assert result.message.startswith(f"{NO_WRITE_PREFIX} the write failed before")
    assert adapter._condemned is True


def test_signer_failure_after_the_view_check_is_typed_and_not_counted_as_a_signature():
    class FailingSigner(_GuardedSubstrate):
        def create_signed_extrinsic(self, call, keypair, era=None, nonce=None, tip=0,
                                    tip_asset_id=None, signature=None):
            raise ConnectionError("socket closed while resolving the era block hash")

    substrate = FailingSigner()
    transport = _guarded_transport(substrate)
    with pytest.raises(NothingSigned, match="nothing was signed or sent") as caught:
        transport.prepare_authority_anchor(netuid=1, payload="anchor")
    assert caught.value.reason == "signing_failed"
    assert isinstance(caught.value.__cause__, ConnectionError)
    assert transport._signing_guard.signatures == 0

    working = _guarded_transport(_GuardedSubstrate())
    working.prepare_authority_anchor(netuid=1, payload="anchor")
    assert working._signing_guard.signatures == 1


@pytest.mark.parametrize("reason,sockets", [("best_head_stale", 4), ("view_unreadable", 1)])
async def test_refused_prepare_replaces_the_signing_socket_a_bounded_number_of_times(
    reason, sockets,
):
    # An indexed epoch is waiting and its window is 20 blocks: a stale signing
    # socket is replaced at once, without the once-a-minute cap, three times in a
    # row. After that the cap applies, so a refusal no new socket cures (every
    # endpoint behind) is not a reconnect on every 15 s tick. A pinned read that
    # some node could not answer is per-request routing: a new socket reaches the
    # same nodes, so none is opened.
    import vidaio.chain.bittensor_adapter as module

    refusing = [True]

    class StalePrepare(AuthorityAnchorTransport):
        def prepare_authority_anchor(self, *, netuid, payload):
            if refusing[0]:
                raise _stale_view(reason)
            return super().prepare_authority_anchor(netuid=netuid, payload=payload)

    opened = []

    def connect():
        opened.append(StalePrepare())
        return opened[-1]

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=FakeTransport(), connect_transport=connect,
    )
    for _ in range(8):  # eight finalizer ticks inside one minute
        with pytest.raises(ChainViewStale):
            await adapter.prepare_authority_anchor(b"anchor")
    # The first socket, then one per immediate replacement.
    assert len(opened) == sockets
    if reason == "view_unreadable":
        return
    assert sockets == 1 + module._PREPARE_IMMEDIATE_RECONNECTS
    # A minute later: one more, and then none again.
    adapter._stale_view_reconnects["anchor"] -= 60.0
    for _ in range(3):
        with pytest.raises(ChainViewStale):
            await adapter.prepare_authority_anchor(b"anchor")
    assert len(opened) == sockets + 1
    # A prepare that succeeds gives the next run of refusals its immediate ones back.
    adapter._stale_view_reconnects["anchor"] -= 60.0
    with pytest.raises(ChainViewStale):
        await adapter.prepare_authority_anchor(b"anchor")
    refusing[0] = False
    await adapter.prepare_authority_anchor(b"anchor")
    refusing[0] = True
    before = len(opened)
    for _ in range(8):
        with pytest.raises(ChainViewStale):
            await adapter.prepare_authority_anchor(b"anchor")
    assert len(opened) == before + module._PREPARE_IMMEDIATE_RECONNECTS


def test_signing_lane_is_judged_by_itself_and_its_idle_probe_reconnects_once_a_minute():
    # Production opens two sockets. The read socket is current; the signing socket,
    # opened an epoch ago, is on a node that fell behind. Asking the read lane says
    # "fresh"; only the signing lane's own answer matters before an anchor.
    main = _DatedTransport(_chain_view())
    opened = []

    def connect():
        opened.append(_DatedTransport(_chain_view(best_age=7200.0, finalized_age=7236.0)))
        return opened[-1]

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1),
        transport=main, connect_transport=connect,
    )
    assert adapter.require_fresh_chain_view().best_block == 1000
    for _ in range(3):
        with pytest.raises(ChainViewStale, match="7200.0s old") as stale:
            adapter.require_fresh_anchor_view()
        assert stale.value.reason == "best_head_stale"
    # Re-read three times from a fresh head before each refusal; while nothing is
    # waiting to be signed, the socket is replaced at most once a minute.
    assert opened[0].view_reads == 3 and len(opened) == 2
    assert main.view_reads == 1 and adapter._condemned is False
    opened[-1].view_result = _chain_view()
    assert adapter.require_fresh_anchor_view().finalized_block == 997


def test_fresh_view_is_read_again_before_refusing_and_unanswered_pins_never_reconnect():
    answers = [_chain_view(best_age=300.0), _chain_view()]

    class Flapping(FakeTransport):
        reads = 0

        def chain_view(self):
            self.reads += 1
            return answers.pop(0)

    transport = Flapping()
    adapter = make_adapter(transport)
    # One answer came from a node that is behind; the next read is current.
    assert adapter.require_fresh_chain_view().best_age_seconds == 6.0
    assert transport.reads == 2 and adapter._condemned is False

    unreadable = ChainViewStale("view_unreadable", "could not be read: UnknownBlock")
    adapter = make_adapter(_DatedTransport(unreadable))
    for _ in range(5):
        with pytest.raises(ChainViewStale):
            adapter.require_fresh_chain_view()
    assert adapter._condemned is False and adapter._consecutive_failures == 0


# --------------------------------------------------------------------------------------
# A signed extrinsic is sent once; "outdated" about a second copy is not a rejection.
# --------------------------------------------------------------------------------------


class _ReplayingSubstrate(FakeSubstrate):
    max_retries = 5
    ws = "socket-1"
    url = "wss://rpc.example.org:443"


class _OutdatedSdk:
    """Answers the write with the pool's 1010 "outdated"; may reconnect while writing."""

    def __init__(self, substrate, guard, *, reconnects: bool):
        self.substrate, self.guard, self.reconnects = substrate, guard, reconnects
        self.retries_seen = []

    def commit_reveal_enabled(self, *, netuid):
        return True

    def _write(self):
        self.retries_seen.append(self.substrate.max_retries)
        self.guard.signatures += 1  # the extrinsic was signed and sent
        if self.reconnects:
            self.substrate.ws = "socket-2"  # the library reopened the connection
        return FakeExtrinsicResponse(
            False,
            "Subtensor returned `SubstrateRequestException(Invalid Transaction)` error."
            " This means: `Transaction is outdated`.",
            error=RuntimeError("Invalid Transaction: Transaction is outdated"),
        )

    def set_weights(self, **kwargs):
        return self._write()

    def set_commitment(self, **kwargs):
        return self._write()


def _replay_transport(*, reconnects: bool):
    substrate = _ReplayingSubstrate()
    guard = types.SimpleNamespace(signatures=0)
    sdk = _OutdatedSdk(substrate, guard, reconnects=reconnects)
    transport = _real_transport_with(sdk, substrate=substrate)
    transport._signing_guard = guard
    return transport, sdk, substrate


def test_sdk_writes_send_once_and_restore_the_library_retry_count():
    transport, sdk, substrate = _replay_transport(reconnects=False)
    transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    with pytest.raises(OSError, match="set_commitment rejected"):
        transport.set_commitment(netuid=1, payload="anchor")
    # While the SDK writes, the library may not re-send the signed bytes on a
    # silent socket; afterwards its own retry count is back.
    assert sdk.retries_seen == [1, 1] and substrate.max_retries == 5


def test_outdated_after_the_connection_changed_is_unknown_not_a_rejection():
    # The same signed bytes may have gone out twice. The node's "outdated" is then
    # about the second copy, once the first is in a block.
    transport, _, _ = _replay_transport(reconnects=True)
    with pytest.raises(OSError, match="earlier copy of the same signed extrinsic") as raised:
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert not isinstance(raised.value, ChainViewStale)  # not a no-write either

    # One connection, one send: "outdated" is the node's answer to that send.
    transport, _, _ = _replay_transport(reconnects=False)
    success, message, _ = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12
    )
    assert success is False and _classify_pool_rejection(message) == "stale_nonce"


# --------------------------------------------------------------------------------------
# The node's real answers (local chain, pinned libraries) and what follows from each.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", ["string", "mapping", "empty", "two"])
def test_authority_submit_still_refuses_an_answer_that_is_not_one_response(shape):
    answers = {"string": "0xabc", "mapping": {"result": _AUTHORITY_TXID}, "empty": deque(),
               "two": deque([{"result": _AUTHORITY_TXID}, {"result": _AUTHORITY_TXID}])}

    class Substrate(FakeSubstrate):
        max_retries, retry_timeout = 5, 60.0

        def make_payload(self, name, method, params):
            return (name, method, params)

        def _make_rpc_request(self, payloads):
            return {"rpc_request": answers[shape]}

    transport = _real_transport_with(FakeSubtensor(commits=[]), substrate=Substrate())
    with pytest.raises(OSError, match="acknowledgement is malformed"):
        transport.submit_authority_anchor(_authority_submission())


def test_temporarily_banned_is_ambiguous_and_the_real_texts_classify():
    banned = SubstrateRequestException(
        "{'code': 1012, 'message': 'Transaction is temporarily banned'}"
    )
    assert _is_ambiguous_transport_error(banned) is True
    assert _is_ambiguous_transport_error(RuntimeError("`Custom type(1012)` error")) is True
    assert _classify_pool_rejection("Transaction is temporarily banned") is None
    for text, kind in (
        ("Invalid Transaction: Transaction is outdated", "stale_nonce"),
        ("Invalid Transaction: Transaction has a bad signature", "bad_proof"),
        ("Invalid Transaction: Transaction has an ancient birth block", "ancient_birth"),
        ("... the nonce was taken by another extrinsic", "nonce_taken"),
    ):
        assert _classify_pool_rejection(text) == kind


class _SettlingSubstrate(FakeSubstrate):
    """Finalized state after a banned answer: who got nonce 7, and in which block."""

    ws, url, max_retries = "socket", "wss://rpc.example.org:443", 5

    def __init__(self, *, state_nonce, included_at=None, finalized=105, executed=True):
        super().__init__()
        self.state_nonce, self.included_at, self.finalized = state_nonce, included_at, finalized
        self.executed = executed
        self.polls = 0
        self.searched = []

    def get_chain_finalised_head(self):
        self.polls += 1
        return "0xfinalized"

    def get_block_number(self, block_hash=None):
        return self.finalized

    def query(self, module, storage_function, params=None, block_hash=None):
        assert (module, storage_function, params) == ("System", "Account", ["hk-0"])
        return types.SimpleNamespace(value={"nonce": self.state_nonce})

    def rpc_request(self, method, params):
        assert method == "chain_getBlockHash"
        self.searched.append(params[0])
        return {"result": f"0x{params[0]:064x}"}

    def get_extrinsics(self, block_hash=None):
        if self.included_at is not None and int(block_hash, 16) == self.included_at:
            return [types.SimpleNamespace(extrinsic_hash=bytes.fromhex(_AUTHORITY_TXID[2:]))]
        return []

    def retrieve_extrinsic_by_hash(self, block_hash, txid):
        return types.SimpleNamespace(
            is_success=self.executed,
            error_message=None if self.executed else {"name": "SettingWeightsTooFast"},
        )


#: The signature under test: nonce 7, signed from a view whose finalized head was 98
#: and whose best head was 100.
_SIGNED = {"hash": _AUTHORITY_TXID, "nonce": 7, "best_block": 100, "finalized_block": 98,
           "address": "hk-0"}


def _answering_transport(substrate, monkeypatch, *, answer):
    """A write that is signed and then answered 1012 "banned" or 1010 "outdated"."""
    import vidaio.chain.bittensor_adapter as module

    guard = types.SimpleNamespace(signatures=0, last_signed=None)

    class Sdk:
        def commit_reveal_enabled(self, *, netuid):
            return True

        def set_weights(self, **kwargs):
            guard.signatures += 1
            guard.last_signed = dict(_SIGNED)
            if answer == "outdated":
                return FakeExtrinsicResponse(
                    False,
                    "Subtensor returned `SubstrateRequestException(Invalid Transaction)`"
                    " error. This means: `Transaction is outdated`.",
                    error=RuntimeError("Invalid Transaction: Transaction is outdated"),
                )
            error = SubstrateRequestException(
                "{'code': 1012, 'message': 'Transaction is temporarily banned'}")
            return FakeExtrinsicResponse(False, "`Custom type(1012)` error", error=error)

    transport = _real_transport_with(Sdk(), substrate=substrate)
    transport._signing_guard = guard
    transport._log = logging.getLogger("test.transport")
    monkeypatch.setattr(module, "_BANNED_SETTLE_SECONDS", 0.0)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    return transport


def _banned_transport(substrate, monkeypatch):
    return _answering_transport(substrate, monkeypatch, answer="banned")


def test_banned_write_whose_hash_is_in_a_finalized_block_is_settled_as_landed(monkeypatch):
    substrate = _SettlingSubstrate(state_nonce=8, included_at=103)
    transport = _banned_transport(substrate, monkeypatch)
    success, message, commit_reveal = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert success is True and commit_reveal is True
    assert "found in finalized block 103" in message


async def test_banned_write_that_lost_its_nonce_is_a_definite_no_write_retried_soon(monkeypatch):
    # Another extrinsic of this account took nonce 7: state has passed it and our
    # hash is in none of the finalized blocks since the view. Nothing landed; this
    # used to stay pending and hold every attempt for about three hours.
    substrate = _SettlingSubstrate(state_nonce=8)
    transport = _banned_transport(substrate, monkeypatch)
    success, message, _ = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert success is False
    # Every finalized block after the one the signature was made from, not after
    # the best head it saw: 99 and 100 are searched too.
    assert "none of the finalized blocks 99..105" in message
    assert substrate.searched == [99, 100, 101, 102, 103, 104, 105]
    assert _classify_pool_rejection(message) == "nonce_taken"
    # The verdict is not the tempo gate, whatever the node's own wording was.
    assert "tempo" not in message.lower() and not is_tempo_gate_message(message)


def test_banned_write_that_finality_has_not_decided_stays_unknown(monkeypatch):
    substrate = _SettlingSubstrate(state_nonce=7)  # state has not passed our nonce
    transport = _banned_transport(substrate, monkeypatch)
    with pytest.raises(SubstrateRequestException, match="temporarily banned"):
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert substrate.polls >= 1


# --------------------------------------------------------------------------------------
# A stale primary fails over; a local secret mistake refuses at once.
# --------------------------------------------------------------------------------------

_PRIMARY, _SECOND, _THIRD = (
    "wss://rpc.example.org:443", "wss://archive.example.net:443", "wss://third.example.net:443")


def test_stale_primary_is_followed_by_each_fallback_before_the_check_gives_up():
    opened = []

    def connect():
        # The second socket (first fallback) is stale too; the third is current.
        view = _chain_view(best_age=400.0) if len(opened) == 0 else _chain_view()
        opened.append(_DatedTransport(view))
        return opened[-1]

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, endpoint=_PRIMARY,
                               fallback_endpoints=(_SECOND, _THIRD)),
        transport=_DatedTransport(_chain_view(best_age=400.0)), connect_transport=connect,
    )
    assert adapter._rotated_config().endpoint == _PRIMARY
    assert adapter.require_fresh_chain_view().best_age_seconds == 6.0
    assert len(opened) == 2
    rotated = adapter._rotated_config()
    assert (rotated.endpoint, rotated.fallback_endpoints) == (_THIRD, (_PRIMARY, _SECOND))


def test_without_a_fallback_a_stale_view_refuses_as_before():
    adapter = make_adapter(_DatedTransport(_chain_view(best_age=400.0)), endpoint=_PRIMARY)
    with pytest.raises(ChainViewStale):
        adapter.require_fresh_chain_view()
    assert adapter._rotated_config().endpoint == _PRIMARY and adapter._next_endpoint() is False


async def test_refused_set_weights_moves_to_the_fallback_and_reconnects_once_a_minute():
    opened = []

    def connect():
        opened.append(FakeTransport(view=make_view(4), uid_map={"hk-0": 0},
                                    set_result=_stale_view()))
        return opened[-1]

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, endpoint=_PRIMARY,
                               fallback_endpoints=(_SECOND,)),
        transport=FakeTransport(view=make_view(4), uid_map={"hk-0": 0},
                                set_result=_stale_view()),
        connect_transport=connect,
    )
    adapter.refresh()
    for _ in range(4):  # four refused writes inside one minute
        result = await adapter.set_weights({1: 1.0}, version_key=0)
        assert result.message.startswith(STALE_CHAIN_VIEW_PREFIX)
    assert len(opened) == 1  # one new socket, not four
    assert adapter._rotated_config().endpoint == _SECOND


def test_local_secret_mistake_refuses_before_any_dial_and_is_never_retried(monkeypatch, caplog):
    from vidaio.chain.endpoint_auth import EndpointAuthError

    monkeypatch.delenv("CHAIN_RPC_KEY", raising=False)
    config = BittensorAdapterConfig(
        validator_hotkey="hk-0", endpoint=_KEYED, endpoint_auth=_KEYED_AUTH)
    dials = []

    def subtensor(**kwargs):
        dials.append(kwargs)
        raise EndpointAuthError("handshake secret of chain.endpoint_auth entry 1 is not set")

    transport, module = _connecting_transport(config, subtensor=subtensor)
    monkeypatch.setattr(module, "install_handshake_headers", lambda table: table)
    monkeypatch.setattr(module.time, "sleep", lambda _: pytest.fail("not retried"))
    with pytest.raises(EndpointAuthError, match=r"entry 1 \(secret_env\) is not set") as unset:
        transport._connect_with_retry(_KEYED)
    assert dials == []  # the secret is read before the first dial
    assert "CHAIN_RPC_KEY" not in str(unset.value)  # what the field holds is not repeated

    # A credential error raised by the dial itself (a rotated-away file) is not
    # retried either, and an ordinary failure says why in the warning.
    monkeypatch.setenv("CHAIN_RPC_KEY", "k3y-7f2c9d41b6a84e0f9c1d")
    with pytest.raises(EndpointAuthError):
        transport._connect_with_retry(_KEYED)
    assert len(dials) == 1

    failures = iter([ConnectionError("HTTP 401"), None])
    transport._bt = types.SimpleNamespace(
        Subtensor=lambda **kwargs: (_ for _ in ()).throw(e) if (e := next(failures)) else "sdk")
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    with caplog.at_level(logging.WARNING, logger="test.transport"):
        assert transport._connect_with_retry(_KEYED) == "sdk"
    [warning] = [r for r in caplog.records if "connect failed" in r.getMessage()]
    assert warning.fields == {"attempt": 1, "error": "ConnectionError: HTTP 401"}


# --------------------------------------------------------------------------------------
# The verdict after a banned answer is not the tempo gate.
# --------------------------------------------------------------------------------------


def test_tempo_gate_is_a_word_and_is_not_found_inside_temporarily():
    from vidaio.chain.bittensor_adapter import _normalize_reject_message

    for gate in ("tempo gate: too soon", "Tempo gate: rate-limit window open (3/100)",
                 "tempo-gated", "TEMPO"):
        assert is_tempo_gate_message(gate) is True
    for other in ("Transaction is temporarily banned", "temporary failure in name resolution",
                  "pool_rejection: nonce_taken: the nonce was taken", ""):
        assert is_tempo_gate_message(other) is False
    # A rate-limit answer that happens to carry the word "temporarily" is still
    # turned into the gate's own wording; it was left as it was before.
    assert _normalize_reject_message("temporarily: SettingWeightsTooFast").startswith(
        "tempo gate: chain rate-limit rejection")


@pytest.mark.parametrize("node_wording", [False, True])
async def test_nonce_taken_verdict_reaches_the_caller_as_a_pool_rejection(monkeypatch, node_wording):
    # The real verdict text, produced by the real settlement, handed to the adapter.
    transport = _banned_transport(_SettlingSubstrate(state_nonce=8), monkeypatch)
    _, verdict, _ = transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    if node_wording:
        # Even with the node's own words in it (as this verdict once had).
        verdict = "Transaction is temporarily banned (1012): " + verdict

    class Settled(FakeTransport):
        def set_weights(self, *, netuid, uids, weights, version_key):
            self.set_calls.append((list(uids), list(weights), version_key))
            return False, verdict, True

    adapter = make_adapter(Settled(view=make_view(4), uid_map={"hk-0": 0}, commit_reveal=True))
    adapter.refresh()
    result = await adapter.set_weights({1: 1.0}, version_key=0)
    assert result.success is False and result.pending_reveal is False
    assert result.message.startswith(f"{POOL_REJECTION_PREFIX} nonce_taken: ")
    assert not is_tempo_gate_message(result.message)
    assert adapter._condemned is True  # the next attempt is judged from a new socket


# --------------------------------------------------------------------------------------
# Settling a signed write by its hash: where the search starts, and what it can say.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("included_at", [99, 100])
def test_extrinsic_in_a_block_at_or_below_the_signing_best_head_is_found(monkeypatch, included_at):
    # The best head the signature saw (100) was on a fork that lost. The canonical
    # chain then put the extrinsic in block 99 or 100, above the finalized block
    # (98) it was signed from. A search starting after the best head misses it and
    # would call a landed commit "nonce taken".
    substrate = _SettlingSubstrate(state_nonce=8, included_at=included_at)
    transport = _banned_transport(substrate, monkeypatch)
    success, message, _ = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert success is True and f"found in finalized block {included_at}" in message


def test_extrinsic_included_but_failed_is_its_own_outcome_not_landed_and_not_nonce_taken(monkeypatch):
    substrate = _SettlingSubstrate(state_nonce=8, included_at=103, executed=False)
    transport = _banned_transport(substrate, monkeypatch)
    success, message, _ = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert success is False
    assert "included in finalized block 103 but its execution failed" in message
    assert "nothing was written" in message
    assert _classify_pool_rejection(message) is None  # it was ours: no nonce was "taken"


def test_inclusion_with_no_readable_result_stays_unknown(monkeypatch):
    substrate = _SettlingSubstrate(state_nonce=8, included_at=103, executed=None)
    transport = _banned_transport(substrate, monkeypatch)
    with pytest.raises(SubstrateRequestException, match="temporarily banned"):
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)


def test_search_that_cannot_cover_every_block_since_the_signature_stays_unknown(monkeypatch):
    import vidaio.chain.bittensor_adapter as module

    # Finality is 100 blocks past the signature; only the last 64 are searched, so
    # "in none of them" would not prove absence. Undecided, never "nonce taken".
    substrate = _SettlingSubstrate(state_nonce=8, finalized=98 + 100)
    transport = _banned_transport(substrate, monkeypatch)
    with pytest.raises(SubstrateRequestException, match="temporarily banned"):
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert len(substrate.searched) == module._BANNED_SETTLE_MAX_BLOCKS

    # At exactly the limit the range is complete and the verdict stands.
    substrate = _SettlingSubstrate(state_nonce=8, finalized=98 + 64)
    transport = _banned_transport(substrate, monkeypatch)
    success, message, _ = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert success is False and "finalized blocks 99..162" in message


def test_nonce_past_ours_with_no_new_finalized_block_decides_nothing(monkeypatch):
    # A node claims the nonce has passed at the very block the signature was made
    # from. There is no block to search, and an empty search proves nothing.
    substrate = _SettlingSubstrate(state_nonce=8, finalized=98)
    transport = _banned_transport(substrate, monkeypatch)
    with pytest.raises(SubstrateRequestException, match="temporarily banned"):
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert substrate.searched == []


def test_signature_record_without_a_finalized_block_is_not_searched_from_a_guess(monkeypatch):
    substrate = _SettlingSubstrate(state_nonce=8)
    transport = _banned_transport(substrate, monkeypatch)
    monkeypatch.delitem(_SIGNED, "finalized_block")
    with pytest.raises(SubstrateRequestException, match="temporarily banned"):
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert substrate.polls == 0 and substrate.searched == []


# -- "outdated" (1010) on the weights path is settled the same way -------------------------


def test_outdated_answer_about_a_commit_that_landed_is_settled_as_landed(monkeypatch):
    # A gateway in front of the node sent the signed bytes twice. The first copy is
    # in block 103; the node's answer to the second is "outdated". One connection,
    # no reconnect: this used to be settled as a rejection and the landed commit
    # abandoned.
    substrate = _SettlingSubstrate(state_nonce=8, included_at=103)
    transport = _answering_transport(substrate, monkeypatch, answer="outdated")
    success, message, commit_reveal = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert success is True and commit_reveal is True
    assert "found in finalized block 103" in message


def test_outdated_answer_with_the_hash_absent_and_the_nonce_passed_is_the_rejection_it_looks_like(
    monkeypatch,
):
    substrate = _SettlingSubstrate(state_nonce=8)
    transport = _answering_transport(substrate, monkeypatch, answer="outdated")
    success, message, _ = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert success is False and _classify_pool_rejection(message) == "stale_nonce"
    assert "Transaction is outdated" in message  # the node's own answer, unchanged
    assert substrate.searched == [99, 100, 101, 102, 103, 104, 105]


def test_outdated_answer_that_finality_has_not_decided_is_unknown_not_a_rejection(monkeypatch):
    substrate = _SettlingSubstrate(state_nonce=7)  # finalized state has not passed ours
    transport = _answering_transport(substrate, monkeypatch, answer="outdated")
    with pytest.raises(OSError, match="could not be settled by its hash") as raised:
        transport.set_weights(netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert not isinstance(raised.value, ChainViewStale)  # something was signed
    assert substrate.polls >= 1


def test_outdated_answer_about_an_inclusion_that_failed_is_a_definite_no_write(monkeypatch):
    substrate = _SettlingSubstrate(state_nonce=8, included_at=101, executed=False)
    transport = _answering_transport(substrate, monkeypatch, answer="outdated")
    success, message, _ = transport.set_weights(
        netuid=1, uids=[2], weights=[U16_MAX], version_key=12)
    assert success is False and "execution failed (name=SettingWeightsTooFast)" in message


# --------------------------------------------------------------------------------------
# Which endpoint a lane is on: leaving a stale primary, saying so, coming back.
# --------------------------------------------------------------------------------------


def _endpoint_adapter(stale, *, fallbacks=(_SECOND,), main=None):
    """An adapter whose sockets are stale exactly on the endpoints named in `stale`."""
    dialed = []

    def connect():
        endpoint = adapter._rotated_config().endpoint
        dialed.append(endpoint)
        view = _chain_view(best_age=7200.0, finalized_age=7236.0) if endpoint in stale \
            else _chain_view()
        return _DatedTransport(view)

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, endpoint=_PRIMARY,
                               fallback_endpoints=tuple(fallbacks)),
        transport=main or _DatedTransport(
            _chain_view(best_age=7200.0) if _PRIMARY in stale else _chain_view()),
        connect_transport=connect,
    )
    return adapter, dialed


def test_signing_lane_probe_leaves_a_stale_primary_for_a_healthy_fallback():
    # The read lane happens to be current; the signing lane's socket is on a
    # primary that answers but is two hours behind. The library fails over only
    # when a connection fails, so a new socket alone would dial the same primary:
    # thirty probes, thirty refusals, the authority holding with every check green.
    stale = {_PRIMARY}
    adapter, dialed = _endpoint_adapter(stale, main=_DatedTransport(_chain_view()))
    with pytest.raises(ChainViewStale, match="7200.0s old"):
        adapter.require_fresh_anchor_view()
    assert dialed == [_PRIMARY]
    # The very next probe is answered by the fallback.
    assert adapter.require_fresh_anchor_view().best_age_seconds == 6.0
    assert dialed == [_PRIMARY, _SECOND]
    for _ in range(28):
        adapter.require_fresh_anchor_view()
    assert dialed == [_PRIMARY, _SECOND]
    assert adapter.endpoint_status()["anchor"] == {
        "endpoint": "wss://archive.example.net:443", "index": 1}


def test_a_lane_behind_the_choice_follows_it_instead_of_walking_it_back():
    # Two endpoints, both lanes on the primary, which then falls behind. The read
    # lane notices first and moves the choice to the fallback. The signing lane is
    # still on its old primary socket: its own refusal must take it to the
    # fallback too, not move the choice on again, which with two endpoints is
    # straight back to the primary that was just left.
    stale: set[str] = set()
    main = _DatedTransport(_chain_view())
    adapter, dialed = _endpoint_adapter(stale, main=main)
    adapter.require_fresh_anchor_view()
    assert dialed == [_PRIMARY]

    stale.add(_PRIMARY)
    behind = _chain_view(best_age=7200.0, finalized_age=7236.0)
    main.view_result = adapter._anchor_transport.view_result = behind
    assert adapter.require_fresh_chain_view().best_age_seconds == 6.0
    assert dialed == [_PRIMARY, _SECOND]

    with pytest.raises(ChainViewStale):
        adapter.require_fresh_anchor_view()  # the old primary socket
    assert adapter._rotated_config().endpoint == _SECOND
    assert adapter.require_fresh_anchor_view().best_age_seconds == 6.0
    assert dialed == [_PRIMARY, _SECOND, _SECOND]


def test_every_connect_logs_the_origin_in_use_and_never_more_than_the_origin(caplog):
    from vidaio.chain.bittensor_adapter import endpoint_origin_for_log

    assert endpoint_origin_for_log(
        "wss://user:s3cr3t-k3y@rpc.example.org/v1/s3cr3t-k3y?api_key=s3cr3t-k3y"
    ) == "wss://rpc.example.org:443"
    assert endpoint_origin_for_log("ws://127.0.0.1:9944/") == "ws://127.0.0.1:9944"
    assert endpoint_origin_for_log("finney") == "finney"
    assert endpoint_origin_for_log("s3cr3t k3y/with?junk") == "unknown"
    assert endpoint_origin_for_log("") == ""

    with caplog.at_level(logging.INFO):
        adapter, _ = _endpoint_adapter({_PRIMARY})
        adapter.require_fresh_chain_view()
    connects = [r.fields for r in caplog.records if r.getMessage() == "subtensor socket connected"]
    assert connects == [
        {"lane": "main", "endpoint": "wss://rpc.example.org:443", "endpoint_index": 0,
         "primary": True},
        {"lane": "main", "endpoint": "wss://archive.example.net:443", "endpoint_index": 1,
         "primary": False},
    ]
    assert adapter.endpoint_status() == {
        "main": {"endpoint": "wss://archive.example.net:443", "index": 1}}

    # A socket that says where it really is (the library failed over while
    # connecting) is believed over the choice.
    class Elsewhere(_DatedTransport):
        def dialed_endpoint(self):
            return _THIRD + "/path?key=s3cr3t-k3y"

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, endpoint=_PRIMARY,
                               fallback_endpoints=(_SECOND, _THIRD)),
        transport=Elsewhere(_chain_view()),
    )
    assert adapter.endpoint_status() == {
        "main": {"endpoint": "wss://third.example.net:443", "index": 2}}
    assert "s3cr3t" not in caplog.text


def test_unanswered_pinned_reads_move_to_a_fallback_only_after_several_in_a_row():
    import vidaio.chain.bittensor_adapter as module

    unreadable = ChainViewStale("view_unreadable", "could not be read: UnknownBlock")
    opened = []

    def connect():
        opened.append(_DatedTransport(_chain_view()))
        return opened[-1]

    main = _DatedTransport(unreadable)
    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, endpoint=_PRIMARY,
                               fallback_endpoints=(_SECOND,)),
        transport=main, connect_transport=connect,
    )
    for _ in range(module._UNREADABLE_REFUSALS_BEFORE_ROTATION - 1):
        with pytest.raises(ChainViewStale):
            adapter.require_fresh_chain_view()
        assert adapter._condemned is False and opened == []
    # One readable answer in between and the count starts again.
    main.view_result = _chain_view()
    adapter.require_fresh_chain_view()
    main.view_result = unreadable
    for _ in range(module._UNREADABLE_REFUSALS_BEFORE_ROTATION - 1):
        with pytest.raises(ChainViewStale):
            adapter.require_fresh_chain_view()
    assert opened == []
    # The pool behind this endpoint does not hold together: go to the next one.
    assert adapter.require_fresh_chain_view().best_age_seconds == 6.0
    assert len(opened) == 1 and adapter._rotated_config().endpoint == _SECOND


def test_primary_is_tried_again_on_a_timer_and_left_again_at_once_if_still_behind():
    import vidaio.chain.bittensor_adapter as module

    stale = {_PRIMARY}
    adapter, dialed = _endpoint_adapter(stale)
    adapter.require_fresh_chain_view()
    assert dialed == [_SECOND] and adapter._left_primary_at is not None
    for _ in range(5):  # sticky until the timer: no socket is opened meanwhile
        adapter.require_fresh_chain_view()
    assert dialed == [_SECOND]

    # Half an hour later the primary is asked again. It is still behind: the same
    # check goes straight back to the fallback (no minute of refusals in between).
    adapter._left_primary_at -= module._PRIMARY_RETURN_SECONDS
    assert adapter.require_fresh_chain_view().best_age_seconds == 6.0
    assert dialed == [_SECOND, _PRIMARY, _SECOND]
    assert adapter._left_primary_at is not None  # and the timer runs again

    # Once it has caught up, the next return stays.
    stale.clear()
    adapter._left_primary_at -= module._PRIMARY_RETURN_SECONDS
    adapter.require_fresh_chain_view()
    assert dialed[-1] == _PRIMARY and adapter._rotated_config().endpoint == _PRIMARY
    assert adapter._left_primary_at is None
    assert adapter.endpoint_status()["main"]["index"] == 0

    # The signing lane comes back the same way, at its own probe.
    stale.add(_PRIMARY)
    adapter, dialed = _endpoint_adapter(stale, main=_DatedTransport(_chain_view()))
    with pytest.raises(ChainViewStale):
        adapter.require_fresh_anchor_view()
    adapter.require_fresh_anchor_view()
    assert dialed == [_PRIMARY, _SECOND]
    stale.clear()
    adapter._left_primary_at -= module._PRIMARY_RETURN_SECONDS
    adapter.require_fresh_anchor_view()
    assert dialed == [_PRIMARY, _SECOND, _PRIMARY]


async def test_signer_that_failed_by_itself_gets_a_new_socket_on_the_same_endpoint():
    class FailingSigner(AuthorityAnchorTransport):
        def prepare_authority_anchor(self, *, netuid, payload):
            raise NothingSigned("signing_failed", "the signer failed: EncodeError")

    dialed = []

    def connect():
        dialed.append(adapter._rotated_config().endpoint)
        return FailingSigner()

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, endpoint=_PRIMARY,
                               fallback_endpoints=(_SECOND,)),
        transport=FakeTransport(), connect_transport=connect,
    )
    for _ in range(3):
        with pytest.raises(NothingSigned):
            await adapter.prepare_authority_anchor(b"anchor")
    assert dialed == [_PRIMARY, _PRIMARY, _PRIMARY]


async def test_refused_prepare_moves_the_signing_lane_to_the_fallback_for_the_next_tick():
    # An indexed epoch is waiting. The signing socket is on a primary that answers
    # but is behind: the prepare is refused, and the next tick's prepare must be
    # signed on the fallback, inside the window.
    dialed = []

    class Prepare(AuthorityAnchorTransport):
        def __init__(self, endpoint):
            super().__init__()
            self.endpoint = endpoint

        def prepare_authority_anchor(self, *, netuid, payload):
            if self.endpoint == _PRIMARY:
                raise _stale_view()
            return super().prepare_authority_anchor(netuid=netuid, payload=payload)

    def connect():
        dialed.append(adapter._rotated_config().endpoint)
        return Prepare(dialed[-1])

    adapter = BittensorChainAdapter(
        BittensorAdapterConfig(validator_hotkey="hk-0", netuid=1, endpoint=_PRIMARY,
                               fallback_endpoints=(_SECOND,)),
        transport=FakeTransport(), connect_transport=connect,
    )
    with pytest.raises(ChainViewStale):
        await adapter.prepare_authority_anchor(b"anchor")
    prepared = await adapter.prepare_authority_anchor(b"anchor")
    assert prepared["extrinsic_hash"] == _AUTHORITY_TXID
    assert dialed == [_PRIMARY, _SECOND]
