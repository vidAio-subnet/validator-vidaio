"""The signing-view guard against scripted nodes and an injected clock.

Nothing here touches a chain or the SDK. A `Node` is one backend's view of the
chain; `FakeSubstrate` is the substrate object the guard wraps, answering from one
node or, for the load-balancer cases, routing each call to one of two.
"""

from __future__ import annotations

import json
import logging
from functools import partial
from types import SimpleNamespace

import pytest

from vidaio.chain import ChainStateUnavailable
from vidaio.chain.signing_guard import (
    ChainViewStale,
    NonceViewIncoherent,
    SigningGuardPolicy,
    check_chain_view,
    install_signing_guards,
    read_chain_view,
    read_signing_view,
    signing_seam_problems,
)

ADDRESS = "5Fsigner"
NOW = 1_800_000_000.0
POLICY = SigningGuardPolicy()


def block_hash(number: int) -> str:
    return f"0x{number:064x}"


class UnknownBlock(Exception):
    """What a node answers for a block hash it has never seen."""


class Node:
    """One backend: blocks up to `best`, 12 s apart, and one account's nonce."""

    def __init__(
        self,
        *,
        best: int,
        finalized: int | None = None,
        best_time: float = NOW - 6.0,
        nonce: int = 5,
        finalized_nonce: int | None = None,
        pool_index: int | None = None,
    ) -> None:
        self.best = best
        self.finalized = best - 3 if finalized is None else finalized
        self.best_time = best_time
        self.nonce = nonce
        self.finalized_nonce = nonce if finalized_nonce is None else finalized_nonce
        self.pool_index = nonce if pool_index is None else pool_index

    def number(self, hash_: str) -> int:
        number = int(hash_, 16)
        if number > max(self.best, self.finalized):
            raise UnknownBlock(f"Header was not found: {hash_}")
        return number

    def time_ms(self, hash_: str) -> int:
        return int((self.best_time - 12.0 * (self.best - self.number(hash_))) * 1000)

    def state_nonce(self, hash_: str) -> int:
        return self.nonce if self.number(hash_) >= self.best else self.finalized_nonce


class FakeSubstrate:
    """The substrate surface the guard reads and wraps."""

    def __init__(self, node: Node | None = None, *, route=None) -> None:
        self._route = route or (lambda method, hash_=None: node)
        self.calls: list[str] = []
        self.signed: list[dict] = []
        #: The pinned library remembers the height of every hash it has resolved and
        #: answers `get_block_hash(height)` from that memory before asking a node.
        self.heights: dict[int, str] = {}

    def _node(self, method: str, hash_: str | None = None) -> Node:
        self.calls.append(method)
        return self._route(method, hash_)

    def get_chain_head(self):
        return block_hash(self._node("chain_getHead").best)

    def get_chain_finalised_head(self):
        return block_hash(self._node("chain_getFinalizedHead").finalized)

    def get_block_number(self, block_hash=None):
        number = self._node("chain_getHeader", block_hash).number(block_hash)
        self.heights[number] = block_hash
        return number

    def get_block_hash(self, block_id):
        if block_id in self.heights:
            return self.heights[block_id]
        node = self._node("chain_getBlockHash")
        return block_hash(block_id) if block_id <= node.best else None

    def query(self, module, storage_function, params=None, block_hash=None):
        assert block_hash is not None, "every guard read must be pinned to a hash"
        node = self._node(f"{module}.{storage_function}", block_hash)
        if (module, storage_function) == ("Timestamp", "Now"):
            return SimpleNamespace(value=node.time_ms(block_hash))
        assert (module, storage_function) == ("System", "Account")
        assert params == [ADDRESS]
        return SimpleNamespace(value={"nonce": node.state_nonce(block_hash)})

    def get_account_next_index(self, account_address):
        assert account_address == ADDRESS
        return self._node("account_nextIndex").pool_index

    def create_signed_extrinsic(
        self,
        call,
        keypair,
        era=None,
        nonce=None,
        tip=0,
        tip_asset_id=None,
        signature=None,
    ):
        self.signed.append({"call": call, "era": era, "nonce": nonce})
        return SimpleNamespace(nonce=nonce, era=era, extrinsic_hash=b"\x5a" * 32)


KEYPAIR = SimpleNamespace(ss58_address=ADDRESS)


def guarded(substrate, *, policy=POLICY, now=NOW):
    log = logging.getLogger("test.signing_guard")
    guard = install_signing_guards(substrate, policy=policy, clock=lambda: now, log=log)
    return guard


# -- the ordinary case ---------------------------------------------------------------


def test_fresh_coherent_view_signs_with_the_pool_index():
    # Two of our extrinsics are still in the pool: the next index runs ahead of state.
    substrate = FakeSubstrate(Node(best=1000, nonce=5, pool_index=7))
    guard = guarded(substrate)
    extrinsic = substrate.create_signed_extrinsic(
        call="call", keypair=KEYPAIR, era={"period": 128}
    )
    assert extrinsic.nonce == 7
    assert substrate.signed == [
        {"call": "call", "era": {"period": 128, "current": 997}, "nonce": 7}
    ]
    view = guard.last_view
    assert (view.chain.best_block, view.chain.finalized_block) == (1000, 997)
    assert view.chain.best_age_seconds == pytest.approx(6.0)
    assert view.chain.finalized_age_seconds == pytest.approx(42.0)
    assert (view.state_nonce_best, view.pool_index, view.nonce) == (5, 7, 7)
    assert guard.refusals == 0
    # The evidence kept with a signed anchor must survive a JSON round trip.
    assert json.loads(json.dumps(view.as_evidence(), allow_nan=False)) == view.as_evidence()


def test_mortal_era_is_counted_from_the_verified_finalized_block_only_when_unset():
    substrate = FakeSubstrate(Node(best=1000))
    guarded(substrate)
    caller_era = {"period": 128}
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, era=caller_era)
    substrate.create_signed_extrinsic(
        call="c", keypair=KEYPAIR, era={"period": 64, "current": 11}
    )
    substrate.create_signed_extrinsic(
        call="c", keypair=KEYPAIR, era={"period": 64, "phase": 3}
    )
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, era=None)
    assert [row["era"] for row in substrate.signed] == [
        {"period": 128, "current": 997},
        {"period": 64, "current": 11},
        {"period": 64, "phase": 3},
        None,
    ]
    assert caller_era == {"period": 128}  # the caller's dict is not written to


def test_pool_index_below_state_signs_with_state_and_says_so(caplog):
    # Production, 2026-12: account_nextIndex answered 20417 from a lagging backend
    # while state at the head said 20419. The extrinsic signed with 20417 was lost.
    substrate = FakeSubstrate(Node(best=1000, nonce=20419, pool_index=20417))
    guarded(substrate)
    with caplog.at_level(logging.ERROR, logger="test.signing_guard"):
        extrinsic = substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert extrinsic.nonce == 20419
    [record] = caplog.records
    assert "below the state nonce" in record.getMessage()
    assert record.fields["pool_index"] == 20417
    assert record.fields["state_nonce_best"] == 20419


def test_guarded_next_index_is_what_the_sdk_reads_before_a_weight_commit():
    substrate = FakeSubstrate(Node(best=1000, nonce=20419, pool_index=20417))
    guarded(substrate)
    assert substrate.get_account_next_index(ADDRESS) == 20419


# -- stale views ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "node,reason,numbers",
    [
        (Node(best=1000, best_time=NOW - 61.0), "best_head_stale", "61.0s old (limit 60s)"),
        (
            Node(best=1000, finalized=990, best_time=NOW - 31.0),
            "finalized_head_stale",
            "finalized head 990 is 151.0s old (limit 150s)",
        ),
        (Node(best=1000, best_time=NOW - 7200.0), "best_head_stale", "7200.0s old"),
        (Node(best=1000, best_time=NOW + 31.0), "head_in_future", "check the host clock"),
        (Node(best=1000, finalized=1001), "finalized_above_best", "not from one chain view"),
    ],
)
def test_stale_or_impossible_view_refuses_and_never_reaches_the_signer(
    node, reason, numbers, caplog
):
    substrate = FakeSubstrate(node)
    guard = guarded(substrate)
    with caplog.at_level(logging.ERROR, logger="test.signing_guard"):
        with pytest.raises(ChainViewStale) as refused:
            substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, era={"period": 128})
    assert refused.value.reason == reason
    assert numbers in str(refused.value)
    assert substrate.signed == []
    assert guard.refusals == 1 and guard.last_view is None
    [record] = caplog.records
    assert record.levelno == logging.ERROR
    assert "refusing to sign" in record.getMessage()
    assert record.fields["reason"] == reason
    assert {"best_block", "best_head_age_seconds", "finalized_block"} <= set(record.fields)
    # The nonce reader the SDK calls on its own refuses in the same way.
    with pytest.raises(ChainViewStale):
        substrate.get_account_next_index(ADDRESS)


def test_ages_at_the_limits_still_sign():
    node = Node(best=1000, finalized=993, best_time=NOW - 60.0)  # finalized: 144 s
    substrate = FakeSubstrate(node)
    guarded(substrate)
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    node.best_time = NOW + 30.0  # a host clock 30 s slow is tolerated
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert len(substrate.signed) == 2


# -- incoherent nonces ---------------------------------------------------------------


@pytest.mark.parametrize(
    "node,text",
    [
        (Node(best=1000, nonce=4, finalized_nonce=6), "a nonce never goes down"),
        (Node(best=1000, nonce=5, pool_index=14), "more than 8 above state nonce 5"),
    ],
)
def test_incoherent_nonce_view_refuses_and_never_reaches_the_signer(node, text):
    substrate = FakeSubstrate(node)
    guard = guarded(substrate)
    with pytest.raises(NonceViewIncoherent, match=text) as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert refused.value.reason == "nonce_incoherent"
    assert substrate.signed == [] and guard.refusals == 1


def test_pool_lead_at_the_bound_is_accepted():
    substrate = FakeSubstrate(Node(best=1000, nonce=5, pool_index=13))
    guarded(substrate)
    assert substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR).nonce == 13


def test_caller_nonce_below_state_is_refused_and_one_at_or_above_is_kept():
    substrate = FakeSubstrate(Node(best=1000, nonce=20419, pool_index=20419))
    guard = guarded(substrate)
    with pytest.raises(NonceViewIncoherent, match="caller nonce 20417 is below") as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=20417)
    assert refused.value.reason == "nonce_below_state"
    assert substrate.signed == [] and guard.refusals == 1
    assert substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=20420).nonce == 20420
    with pytest.raises(TypeError):
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=True)


# -- two backends behind one endpoint ------------------------------------------------


def two_backends(lagging_serves):
    """A load balancer: `lagging_serves` names the calls the lagging node answers."""
    fresh = Node(best=9_012_345, nonce=20419, pool_index=20419)
    lagging = Node(best=9_012_345 - 600, best_time=NOW - 7200.0, nonce=20417)
    substrate = FakeSubstrate(
        route=lambda method, hash_=None: lagging if method in lagging_serves else fresh
    )
    return substrate, fresh, lagging


def test_lagging_backend_answering_only_the_pool_index_cannot_lower_the_nonce():
    substrate, _, _ = two_backends({"account_nextIndex"})
    guarded(substrate)
    assert substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR).nonce == 20419


@pytest.mark.parametrize(
    "lagging_serves",
    [
        {"chain_getHeader"},  # cannot resolve the head hash a fresh node named
        {"Timestamp.Now"},  # cannot date it
        {"System.Account"},  # cannot read state at it
    ],
)
def test_lagging_backend_that_does_not_know_a_pinned_hash_makes_the_view_unreadable(
    lagging_serves,
):
    substrate, _, _ = two_backends(lagging_serves)
    guard = guarded(substrate)
    with pytest.raises(ChainViewStale) as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, era={"period": 128})
    assert refused.value.reason == "view_unreadable"
    assert "UnknownBlock" in str(refused.value)
    assert isinstance(refused.value.__cause__, UnknownBlock)
    assert substrate.signed == [] and guard.refusals == 1


def test_lagging_backend_answering_the_head_is_seen_as_a_stale_head():
    substrate, _, _ = two_backends({"chain_getHead", "chain_getHeader", "Timestamp.Now"})
    guarded(substrate)
    with pytest.raises(ChainViewStale) as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    # Finalized came from the fresh node and sits above the lagging node's best.
    assert refused.value.reason in {"view_unreadable", "finalized_above_best"}
    assert substrate.signed == []


def test_lagging_backend_answering_everything_is_a_stale_head_with_its_numbers():
    substrate, _, lagging = two_backends(
        {"chain_getHead", "chain_getFinalizedHead", "chain_getHeader", "Timestamp.Now",
         "System.Account", "account_nextIndex"}
    )
    guarded(substrate)
    with pytest.raises(ChainViewStale, match="7200.0s old") as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert refused.value.reason == "best_head_stale"
    assert refused.value.fields["best_block"] == lagging.best
    assert substrate.signed == []


# -- malformed answers ---------------------------------------------------------------


@pytest.mark.parametrize(
    "method,answer",
    [
        ("get_chain_head", lambda: None),
        ("get_chain_finalised_head", lambda: ""),
        ("get_block_number", lambda block_hash=None: True),
        ("get_account_next_index", lambda address: -1),
        ("query", lambda **kwargs: SimpleNamespace(value=None)),
        ("query", lambda **kwargs: SimpleNamespace(value=0)),
    ],
)
def test_malformed_answer_is_an_unreadable_view_not_a_signature(method, answer):
    substrate = FakeSubstrate(Node(best=1000))
    setattr(substrate, method, answer)
    with pytest.raises(ChainViewStale) as refused:
        read_signing_view(substrate, ADDRESS, clock=lambda: NOW)
    assert refused.value.reason == "view_unreadable"


def test_chain_view_alone_reads_no_nonce():
    substrate = FakeSubstrate(Node(best=1000))
    view = read_chain_view(substrate, clock=lambda: NOW)
    check_chain_view(view, POLICY)
    assert "System.Account" not in substrate.calls
    assert "account_nextIndex" not in substrate.calls
    assert view.as_fields() == {
        "best_block": 1000,
        "best_head_age_seconds": 6.0,
        "finalized_block": 997,
        "finalized_head_age_seconds": 42.0,
    }


# -- what a refusal is, and what the guard needs -------------------------------------


def test_a_refusal_is_retryable_and_unknown_but_never_a_timeout():
    refusal = ChainViewStale("best_head_stale", "best head 1 is 99.0s old (limit 60s)")
    assert isinstance(refusal, OSError)
    assert isinstance(refusal, ChainStateUnavailable)
    assert not isinstance(refusal, TimeoutError)
    assert str(refusal) == "best head 1 is 99.0s old (limit 60s)"
    assert issubclass(NonceViewIncoherent, ChainViewStale)


@pytest.mark.parametrize(
    "best,finalized",
    [(23.9, 150.0), (240.1, 300.0), (60.0, 59.9), (float("nan"), 150.0), (60.0, float("inf"))],
)
def test_policy_rejects_thresholds_that_would_disable_or_break_the_guard(best, finalized):
    with pytest.raises(ValueError):
        SigningGuardPolicy(best, finalized)


def test_policy_defaults_and_bounds():
    assert (POLICY.max_best_head_age_seconds, POLICY.max_finalized_head_age_seconds) == (60.0, 150.0)
    SigningGuardPolicy(24.0, 24.0)
    SigningGuardPolicy(240.0, 3600.0)


def test_install_refuses_a_substrate_whose_signing_surface_moved():
    class Moved(FakeSubstrate):
        def create_signed_extrinsic(self, call, keypair, mortality=None):  # no era/nonce
            raise AssertionError("must never be wrapped or called")

    substrate = Moved(Node(best=1000))
    assert signing_seam_problems(substrate) == [
        "SubstrateInterface.create_signed_extrinsic lacks era, nonce"
    ]
    with pytest.raises(RuntimeError, match="create_signed_extrinsic lacks era, nonce"):
        guarded(substrate)

    class Missing(FakeSubstrate):
        get_account_next_index = None

    assert signing_seam_problems(Missing(Node(best=1000))) == [
        "SubstrateInterface.get_account_next_index is missing"
    ]


def test_seam_check_reads_through_the_failover_wrapper_and_the_guard_survives_it():
    """The pinned failover substrate hides every method behind `(*args, **kwargs)`."""

    class Failover(FakeSubstrate):
        def __init__(self, node):
            super().__init__(node)
            names = [
                "get_chain_head", "get_chain_finalised_head", "get_block_number",
                "get_block_hash", "query", "get_account_next_index",
                "create_signed_extrinsic",
            ]
            self._original_methods = {name: getattr(self, name) for name in names}
            for name in names:
                setattr(self, name, partial(self._retry, name))

        def _retry(self, method_name, *args, **kwargs):
            return self._original_methods[method_name](*args, **kwargs)

    substrate = Failover(Node(best=1000, nonce=5, pool_index=6))
    assert signing_seam_problems(substrate) == []
    guarded(substrate)
    assert substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR).nonce == 6
    assert signing_seam_problems(FakeSubstrate) == []  # the class, as at image build


def test_signer_that_fails_after_the_check_raises_a_typed_no_write():
    from vidaio.chain.signing_guard import NothingSigned

    class Failing(FakeSubstrate):
        def create_signed_extrinsic(self, call, keypair, era=None, nonce=None, tip=0,
                                    tip_asset_id=None, signature=None):
            raise TimeoutError("era block hash read timed out")

    substrate = Failing(Node(best=1000))
    guard = guarded(substrate)
    with pytest.raises(NothingSigned, match="nothing was signed or sent") as failed:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert failed.value.reason == "signing_failed"
    assert isinstance(failed.value.__cause__, TimeoutError)
    assert not isinstance(failed.value, TimeoutError)  # it is not a lost response
    assert (guard.signatures, guard.refusals, guard.last_view) == (0, 1, None)

    working = FakeSubstrate(Node(best=1000))
    counted = guarded(working)
    working.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    working.get_account_next_index(ADDRESS)  # a nonce read is not a signature
    assert counted.signatures == 1


# -- an endpoint that routes EVERY call to one of several nodes ---------------------------
#
# Healthy nodes disagree for a block or two, and one node may be hours behind. Each call
# of a view can land on any of them. The guard must sign through the first kind of
# disagreement within a bound, and must never sign a nonce or an era from the second.

from vidaio.chain import signing_guard
from vidaio.chain.signing_guard import read_fresh_chain_view

import random

TRUE_NONCE = 20419
_TRIES = signing_guard.PINNED_READ_ATTEMPTS
#: Per view: two heads, each asked up to three times with two pinned reads of three
#: tries behind it; two pinned nonce reads; one pool read. Times three views.
WORST_CASE_READS = signing_guard.VIEW_ATTEMPTS * (
    2 * _TRIES * (1 + 2 * _TRIES) + 2 * _TRIES + 1
)


def routed(nodes, seed=0):
    """Every call goes to a node picked at random: a gateway shared with other clients."""
    pick = random.Random(seed)
    return FakeSubstrate(route=lambda method, hash_=None: pick.choice(nodes))


def pool(*, healthy=3, few_blocks=0, hours=0):
    head = 9_012_345
    nodes = [Node(best=head, nonce=TRUE_NONCE) for _ in range(healthy)]
    # Three blocks behind: its head is 42 s old, inside the limit, but it does not
    # yet know the newest hashes the others name.
    nodes += [Node(best=head - 3, best_time=NOW - 42.0, nonce=TRUE_NONCE)
              for _ in range(few_blocks)]
    # Hours behind: an old head, an old nonce, an old pool.
    nodes += [Node(best=head - 600, best_time=NOW - 7206.0, nonce=TRUE_NONCE - 2)
              for _ in range(hours)]
    return nodes


def test_worst_case_guard_reads_per_signature_is_the_documented_bound():
    assert WORST_CASE_READS == 147


@pytest.mark.parametrize("seed", range(8))
def test_node_a_few_blocks_behind_does_not_block_signing_beyond_the_retry_bound(seed):
    substrate = routed(pool(healthy=3, few_blocks=1), seed)
    guard = guarded(substrate)
    extrinsic = substrate.create_signed_extrinsic(
        call="c", keypair=KEYPAIR, era={"period": 128}
    )
    assert extrinsic.nonce == TRUE_NONCE
    assert extrinsic.era["current"] in {9_012_342, 9_012_339}  # a recent finalized block
    assert substrate.signed[-1]["nonce"] == TRUE_NONCE
    assert guard.refusals == 0 and guard.signatures == 1
    assert guard.view_retries <= signing_guard.VIEW_ATTEMPTS - 1
    assert len(substrate.calls) <= WORST_CASE_READS


def test_node_hours_behind_never_gets_its_nonce_or_era_signed():
    # One node in five is hours behind and every call may land on it. Whatever is
    # signed carries the true nonce and an era counted from a recent finalized block;
    # the lagging node's 20417 and its old head never reach a signature.
    substrate = routed(pool(healthy=3, few_blocks=1, hours=1), seed=7)
    guard = guarded(substrate)
    signed = refused = 0
    for _ in range(200):
        before = len(substrate.calls)
        try:
            extrinsic = substrate.create_signed_extrinsic(
                call="c", keypair=KEYPAIR, era={"period": 128}
            )
        except ChainViewStale:
            refused += 1
        else:
            signed += 1
            assert extrinsic.nonce == TRUE_NONCE
            assert extrinsic.era["current"] >= 9_012_339
        assert len(substrate.calls) - before <= WORST_CASE_READS
    # It gets through nearly every time, each time within the bound; a refusal is
    # the fail-closed end of the bounded retries, never a bad signature.
    assert signed + refused == 200 and signed >= 190
    assert guard.refusals == refused and guard.signatures == signed
    assert all(row["nonce"] == TRUE_NONCE for row in substrate.signed)


def test_endpoint_whose_every_node_is_behind_still_refuses_after_the_bounded_retries():
    substrate = routed(pool(healthy=0, hours=3))
    guard = guarded(substrate)
    with pytest.raises(ChainViewStale, match="7206.0s old") as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert refused.value.reason == "best_head_stale"
    assert "check this host's clock" in str(refused.value)  # either side may be wrong
    assert substrate.signed == [] and guard.refusals == 1
    assert guard.view_retries == signing_guard.VIEW_ATTEMPTS - 1
    # Three views, and in each the stale head was asked for three times.
    assert substrate.calls.count("chain_getHead") == signing_guard.VIEW_ATTEMPTS * _TRIES
    assert len(substrate.calls) <= WORST_CASE_READS
    with pytest.raises(ChainViewStale):
        read_fresh_chain_view(substrate, POLICY, clock=lambda: NOW)


class SubstrateRequestException(Exception):
    """Stands in for the chain library's base request error."""


class MaxRetriesExceeded(SubstrateRequestException):
    """What the pinned library raises when a read got no answer: not a TimeoutError."""


class FailoverGaveUp(MaxRetriesExceeded):
    """A subclass: the name is looked for anywhere in the class hierarchy."""


@pytest.mark.parametrize(
    "timeout", [TimeoutError, MaxRetriesExceeded, FailoverGaveUp],
    ids=["builtin", "library", "library-subclass"],
)
def test_timed_out_read_is_not_asked_again(timeout):
    substrate = FakeSubstrate(Node(best=1000))
    reads = []

    def slow_header(block_hash=None):
        reads.append(block_hash)
        raise timeout("no answer in 60 s")

    substrate.get_block_number = slow_header
    guarded(substrate)
    with pytest.raises(ChainViewStale) as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert refused.value.reason == "view_unreadable"
    assert len(reads) == 1  # one pinned read, one view: a timeout is not multiplied
    assert signing_guard.is_timeout(refused.value) is True


def test_a_read_some_node_cannot_answer_is_still_asked_again_and_is_no_timeout():
    # The control for the test above: an ordinary request error (a node that does
    # not know the hash) is what the bounded re-reads are for.
    substrate = FakeSubstrate(Node(best=1000))
    reads = []

    def unknown_header(block_hash=None):
        reads.append(block_hash)
        raise SubstrateRequestException("Header was not found")

    substrate.get_block_number = unknown_header
    guarded(substrate)
    with pytest.raises(ChainViewStale) as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert signing_guard.is_timeout(refused.value) is False
    assert len(reads) == signing_guard.VIEW_ATTEMPTS * _TRIES


def test_no_new_view_is_read_once_the_retry_budget_is_spent(monkeypatch):
    # Every node is behind, so every view is stale. Each view here takes 11 s on the
    # monotonic clock, past the budget: the first refusal stands, no second view.
    substrate = routed(pool(healthy=0, hours=3))
    guard = guarded(substrate)
    ticks = iter(range(0, 10_000, 11))
    monkeypatch.setattr(signing_guard.time, "monotonic", lambda: float(next(ticks)))
    with pytest.raises(ChainViewStale):
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert substrate.calls.count("chain_getHead") == _TRIES  # one view, not three
    assert guard.view_retries == 0 and guard.refusals == 1


def test_a_stale_head_asked_again_keeps_the_highest_answer_not_the_last():
    # Three answers to the same head question, all too old, from three nodes. The
    # one reported (and refused) is the highest, whichever order they came in.
    answers = [
        Node(best=1000, best_time=NOW - 70.0),
        Node(best=990, best_time=NOW - 190.0),
        Node(best=995, best_time=NOW - 130.0),
    ]
    by_height = {node.best: node for node in answers}
    heads = list(answers)

    def route(method, hash_=None):
        if method == "chain_getHead":
            return heads.pop(0)
        if method == "chain_getFinalizedHead":
            return answers[0]
        return by_height.get(int(hash_, 16), answers[0])

    view = read_chain_view(FakeSubstrate(route=route), clock=lambda: NOW, policy=POLICY)
    assert heads == [] and view.best_block == 1000
    assert view.best_age_seconds == 70.0
    with pytest.raises(ChainViewStale, match="best head 1000 is 70.0s old"):
        check_chain_view(view, POLICY)


# -- the moment of signing ----------------------------------------------------------------


def test_view_that_aged_past_its_limit_while_the_nonce_was_read_is_not_signed():
    # The heads were 6 s old when they were read. The nonce reads that follow were
    # slow: five minutes later the same view is far past its limit.
    now = [NOW]
    substrate = FakeSubstrate(Node(best=1000))
    inner = substrate.get_account_next_index

    def slow_pool_read(account_address):
        now[0] += 300.0
        return inner(account_address)

    substrate.get_account_next_index = slow_pool_read
    guard = install_signing_guards(substrate, policy=POLICY, clock=lambda: now[0],
                                   log=logging.getLogger("test.signing_guard"))
    with pytest.raises(ChainViewStale, match="best head 1000 is 306.0s old") as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert refused.value.reason == "best_head_stale"
    assert substrate.signed == [] and (guard.signatures, guard.refusals) == (0, 1)


def test_reused_view_is_checked_against_the_clock_again_before_it_signs():
    # Read for the nonce with a best head 58 s old (limit 60). The signature follows
    # 4 s later, inside the reuse window, from the same view: now 62 s old.
    now = [NOW]
    substrate = FakeSubstrate(Node(best=1000, best_time=NOW - 58.0))
    guard = install_signing_guards(substrate, policy=POLICY, clock=lambda: now[0],
                                   log=logging.getLogger("test.signing_guard"))
    nonce = substrate.get_account_next_index(ADDRESS)
    now[0] += 4.0
    with pytest.raises(ChainViewStale, match="best head 1000 is 62.0s old"):
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=nonce)
    assert substrate.calls.count("chain_getHead") == 1  # it was the reused view
    assert substrate.signed == [] and guard.signatures == 0

    # The control: two seconds younger, the same sequence signs from one view.
    now = [NOW]
    substrate = FakeSubstrate(Node(best=1000, best_time=NOW - 56.0))
    guard = install_signing_guards(substrate, policy=POLICY, clock=lambda: now[0],
                                   log=logging.getLogger("test.signing_guard"))
    nonce = substrate.get_account_next_index(ADDRESS)
    now[0] += 4.0
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=nonce)
    assert substrate.calls.count("chain_getHead") == 1 and guard.signatures == 1


def test_era_is_not_signed_when_the_library_resolves_the_finalized_height_differently():
    # The library signs the era over the hash IT resolves by number, from its own
    # memory. Here that memory holds another hash for the view's finalized height.
    substrate = FakeSubstrate(Node(best=1000))
    guard = guarded(substrate)
    inner = substrate.get_block_hash
    substrate.get_block_hash = lambda block_id: block_hash(block_id + 7)
    with pytest.raises(ChainViewStale, match="finalized block 997 to another hash") as refused:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, era={"period": 128})
    assert refused.value.reason == "era_block_mismatch"
    assert substrate.signed == [] and (guard.signatures, guard.refusals) == (0, 1)

    # A height the node behind the library does not have is no agreement either.
    substrate.get_block_hash = lambda block_id: None
    with pytest.raises(ChainViewStale):
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, era={"period": 128})

    # Unreadable is a refusal too, typed as an unreadable view.
    def broken(block_id):
        raise SubstrateRequestException("socket closed")

    substrate.get_block_hash = broken
    with pytest.raises(ChainViewStale) as unreadable:
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, era={"period": 128})
    assert unreadable.value.reason == "view_unreadable" and substrate.signed == []

    # An era the caller counted itself is the caller's: the height is not asked.
    substrate.create_signed_extrinsic(
        call="c", keypair=KEYPAIR, era={"period": 128, "current": 900})
    substrate.get_block_hash = inner
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, era={"period": 128})
    assert guard.signatures == 2


def test_what_was_signed_names_the_finalized_block_a_search_for_it_starts_after():
    substrate = FakeSubstrate(Node(best=1000, nonce=5))
    guard = guarded(substrate)
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR)
    assert guard.last_signed == {
        "hash": "0x" + "5a" * 32, "nonce": 5, "best_block": 1000,
        "finalized_block": 997, "address": ADDRESS,
    }


def test_weight_commit_costs_one_view_and_signs_the_nonce_that_view_chose(monkeypatch):
    # The SDK reads the nonce, then signs with it. The view checked for the first is
    # the one the second signs from: one view, one nonce.
    now = [NOW]
    substrate = FakeSubstrate(Node(best=1000, nonce=5, pool_index=6))
    install_signing_guards(substrate, policy=POLICY, clock=lambda: now[0],
                           log=logging.getLogger("test.signing_guard"))
    nonce = substrate.get_account_next_index(ADDRESS)
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=nonce,
                                      era={"period": 128})
    assert substrate.calls.count("chain_getHead") == 1
    assert substrate.signed[-1] == {"call": "c", "era": {"period": 128, "current": 997},
                                    "nonce": 6}

    # Used once: the next signature reads its own view.
    substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=6)
    assert substrate.calls.count("chain_getHead") == 2

    # Not reused after a few seconds, for another nonce, or for another account.
    for mutate in ("late", "other-nonce"):
        heads = substrate.calls.count("chain_getHead")
        nonce = substrate.get_account_next_index(ADDRESS)
        if mutate == "late":
            now[0] += signing_guard.VIEW_REUSE_SECONDS + 0.1
        else:
            nonce += 1
        substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=nonce)
        assert substrate.calls.count("chain_getHead") == heads + 2


def test_caller_nonce_the_pool_shows_as_taken_is_never_signed(caplog):
    # State says 5, the pool already holds our 5 and 6. A caller that still passes 5
    # (or 6) would compete with its own pending extrinsic.
    substrate = FakeSubstrate(Node(best=1000, nonce=5, pool_index=7))
    guarded(substrate)
    with caplog.at_level(logging.ERROR, logger="test.signing_guard"):
        assert substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=5).nonce == 7
        assert substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=6).nonce == 7
    assert [r.fields["caller_nonce"] for r in caplog.records] == [5, 6]
    assert substrate.create_signed_extrinsic(call="c", keypair=KEYPAIR, nonce=8).nonce == 8
