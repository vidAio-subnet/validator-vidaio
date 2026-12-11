"""Refuse to sign an extrinsic from a chain view that is stale or does not add up.

A signed extrinsic takes two facts from whichever node answers: the account nonce,
and the block its mortal era is counted from. Behind a load balancer those answers
can come from a backend that is hours behind the head. A nonce that is too low is
rejected or dropped without a word, and an era counted from an old block is dead on
arrival, so the write is lost while the caller believes it was sent.

This module reads those facts at two pinned block hashes (best and finalized),
dates both heads by their own `Timestamp.Now`, and refuses to sign unless every
answer can be true of one recent chain. A refusal signs nothing and sends nothing:
it is never an ambiguous submission.

No SDK is imported here. The substrate object is duck-typed, so the whole module is
unit-tested against small fakes.
"""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable

from vidaio.chain.adapter import ChainStateUnavailable

__all__ = [
    "NO_WRITE_PREFIX",
    "POOL_REJECTION_PREFIX",
    "STALE_CHAIN_VIEW_PREFIX",
    "ChainView",
    "ChainViewStale",
    "NonceViewIncoherent",
    "NothingSigned",
    "SigningGuard",
    "SigningGuardPolicy",
    "SigningView",
    "check_chain_view",
    "check_signing_view",
    "install_signing_guards",
    "is_timeout",
    "read_chain_view",
    "read_fresh_chain_view",
    "read_signing_view",
    "retry_views",
    "signing_seam_problems",
    "substrate_method",
]

#: Prefix of a `SetWeightsResult.message` for a write the signer refused. Nothing
#: was signed or sent; the weight-setter reads the prefix to settle the attempt as
#: a definite no-write and retry soon instead of waiting a full cadence.
STALE_CHAIN_VIEW_PREFIX = "stale_chain_view:"

#: Prefix of a `SetWeightsResult.message` for a write that failed before any
#: extrinsic was signed (`NothingSigned`): the view may have been fine, but no
#: bytes existed, so nothing was sent. Settled and retried like a refusal, under
#: its own name so it is not mistaken for a stale endpoint.
NO_WRITE_PREFIX = "no_write_before_signing:"

#: Prefix of a `SetWeightsResult.message` for a write the node's transaction pool
#: rejected for a reason that depends on the answering node's view (a nonce it
#: thinks is spent, a bad proof, an ancient era, a competing entry). The rejection
#: is definite; the adapter reconnects and the weight-setter retries soon.
POOL_REJECTION_PREFIX = "pool_rejection:"

#: A head dated further ahead of the local clock than this is not believed. It
#: means the host clock is wrong or the answer is not a real head; either way the
#: age of the view cannot be judged.
MAX_HEAD_FUTURE_SECONDS = 30.0

#: The pool may hold a few of our own pending extrinsics, so its next index can run
#: ahead of the state nonce. It cannot honestly run this far ahead of it.
MAX_POOL_NONCE_LEAD = 8

#: An endpoint may route every call to a different node. Healthy nodes disagree for
#: a block or two (one has not imported the newest head yet), and one answer in a
#: view of nine must not cost the whole attempt. So a read pinned to a hash is
#: asked again when a node cannot answer it, and a view that does not hold
#: together is read again from a fresh head, before anything is refused. All of it
#: is bounded: this many tries per pinned read, this many views, and no new view
#: once the budget in seconds is spent. After that the refusal stands.
PINNED_READ_ATTEMPTS = 3
VIEW_ATTEMPTS = 3
VIEW_RETRY_BUDGET_SECONDS = 10.0

#: A view checked for `get_account_next_index` is reused by the
#: `create_signed_extrinsic` that follows it for the same account within this many
#: seconds (the SDK calls the two back to back for a weight commit).
VIEW_REUSE_SECONDS = 5.0

#: Appended to a stale-head message: the age is this host's clock minus the
#: block's timestamp, so either side can be the one that is wrong.
_CLOCK_HINT = "; if the endpoint's head is current, check this host's clock"

#: Bounds on the best-head threshold. Two blocks is the least that does not refuse
#: on ordinary jitter; above four minutes the check no longer protects an era.
MIN_BEST_HEAD_AGE_SECONDS = 24.0
MAX_BEST_HEAD_AGE_SECONDS = 240.0


class ChainViewStale(ChainStateUnavailable, OSError):
    """The node's view is too old, unreadable or contradictory; nothing was signed.

    It is an `OSError` so the retry envelopes around chain writes treat it as "try
    again later", and a `ChainStateUnavailable` so readers treat it as UNKNOWN.
    It is never an ambiguous submission: no bytes were signed, none were sent.

    `reason` is a short machine label (a metric label and a hold reason); `fields`
    carries the numbers behind the refusal for the log line.
    """

    def __init__(
        self, reason: str, message: str, fields: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.fields: dict[str, Any] = dict(fields or {})


class NonceViewIncoherent(ChainViewStale):
    """The state nonce and the pool's next index cannot both come from one chain."""


class NothingSigned(ChainViewStale):
    """A write failed before any extrinsic was signed, so none can have been sent.

    The view may have been fine: the signer itself failed after the check (a read
    it makes on its own, a dropped socket), or the SDK failed on a read it makes
    before it signs. It is handled exactly like a refusal, and for the same
    reason: without a signature there are no bytes to land, so the attempt is a
    definite no-write and must never be recorded as ambiguous.
    """


@dataclass(frozen=True)
class SigningGuardPolicy:
    """How old a head may be before nothing is signed from it."""

    max_best_head_age_seconds: float = 60.0
    max_finalized_head_age_seconds: float = 150.0

    def __post_init__(self) -> None:
        best = float(self.max_best_head_age_seconds)
        finalized = float(self.max_finalized_head_age_seconds)
        if not math.isfinite(best) or not (
            MIN_BEST_HEAD_AGE_SECONDS <= best <= MAX_BEST_HEAD_AGE_SECONDS
        ):
            raise ValueError(
                "max_best_head_age_seconds must be between "
                f"{MIN_BEST_HEAD_AGE_SECONDS:g} and {MAX_BEST_HEAD_AGE_SECONDS:g}, "
                f"got {self.max_best_head_age_seconds!r}"
            )
        if not math.isfinite(finalized) or finalized < best:
            raise ValueError(
                "max_finalized_head_age_seconds must be finite and at least "
                f"max_best_head_age_seconds ({best:g}), got "
                f"{self.max_finalized_head_age_seconds!r}"
            )


@dataclass(frozen=True)
class ChainView:
    """Best and finalized heads, each dated by the chain's own block timestamp."""

    best_hash: str
    best_block: int
    #: `Timestamp.Now` at the best head, epoch seconds.
    best_time: float
    finalized_hash: str
    finalized_block: int
    finalized_time: float
    #: Local clock (epoch seconds) once every read had returned.
    observed_at: float

    @property
    def best_age_seconds(self) -> float:
        return self.observed_at - self.best_time

    @property
    def finalized_age_seconds(self) -> float:
        return self.observed_at - self.finalized_time

    def as_fields(self) -> dict[str, Any]:
        """The numbers an operator needs in a log line."""
        return {
            "best_block": self.best_block,
            "best_head_age_seconds": round(self.best_age_seconds, 1),
            "finalized_block": self.finalized_block,
            "finalized_head_age_seconds": round(self.finalized_age_seconds, 1),
        }


@dataclass(frozen=True)
class SigningView:
    """A `ChainView` plus the nonce facts for one account, read at the same hashes."""

    chain: ChainView
    address: str
    #: `System.Account(address).nonce` at the pinned best hash.
    state_nonce_best: int
    #: The same storage item at the pinned finalized hash.
    state_nonce_finalized: int
    #: The node's `account_nextIndex` (state plus this account's pool entries).
    pool_index: int

    @property
    def nonce(self) -> int:
        """The nonce to sign with: never below what state at the best head says."""
        return max(self.state_nonce_best, self.pool_index)

    def as_fields(self) -> dict[str, Any]:
        return {
            **self.chain.as_fields(),
            "state_nonce_best": self.state_nonce_best,
            "state_nonce_finalized": self.state_nonce_finalized,
            "pool_index": self.pool_index,
            "nonce": self.nonce,
        }

    def as_evidence(self) -> dict[str, Any]:
        """JSON-compatible record of what a signature was based on."""
        return {
            "best_hash": self.chain.best_hash,
            "best_block": self.chain.best_block,
            "best_time": self.chain.best_time,
            "finalized_hash": self.chain.finalized_hash,
            "finalized_block": self.chain.finalized_block,
            "finalized_time": self.chain.finalized_time,
            "observed_at": self.chain.observed_at,
            "state_nonce_best": self.state_nonce_best,
            "state_nonce_finalized": self.state_nonce_finalized,
            "pool_index": self.pool_index,
            "nonce": self.nonce,
        }


# --------------------------------------------------------------------------------------
# Reading.
# --------------------------------------------------------------------------------------


def _require_hash(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.startswith("0x") or len(value) < 4:
        raise ValueError(f"node returned no usable {label} head hash")
    return value


def _require_count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"node returned an invalid {label}: {value!r}")
    return value


#: The chain library's own "gave up waiting" exception, by class name. It is not a
#: `TimeoutError`, and the library is not imported here, so it is recognised by
#: name anywhere in an exception's class hierarchy.
_LIBRARY_TIMEOUT_NAMES = frozenset({"MaxRetriesExceeded"})


def is_timeout(exc: BaseException | None) -> bool:
    """Whether this exception, or anything it was raised from, is a timeout.

    A read that timed out already cost a full receive timeout (a minute on the
    pinned library, which then raises its own `MaxRetriesExceeded`, not a
    `TimeoutError`). Asking again multiplies that wait and tells nothing new, so
    such a read is never repeated.
    """
    seen = 0
    while exc is not None and seen < 8:
        if isinstance(exc, TimeoutError):
            return True
        if _LIBRARY_TIMEOUT_NAMES.intersection(
            base.__name__ for base in type(exc).__mro__
        ):
            return True
        exc, seen = exc.__cause__, seen + 1
    return False


def _pinned(read: Callable[[], Any]) -> Any:
    """Ask a read pinned to a block hash again when a node cannot answer it.

    Behind per-request routing the node that gets this call may not have the
    block another node just named. Another try usually reaches one that has. A
    timeout is not retried, whether it is a `TimeoutError` or the library's own
    exception for one: that is a slow socket, not a node that is a block behind,
    and repeating it only multiplies the wait.
    """
    for attempt in range(1, PINNED_READ_ATTEMPTS + 1):
        try:
            return read()
        except Exception as exc:  # noqa: BLE001 - retried, then reported by the caller
            if attempt == PINNED_READ_ATTEMPTS or is_timeout(exc):
                raise
    raise AssertionError("unreachable")


def _head_number(substrate: Any, block_hash: str, label: str) -> int:
    return _require_count(
        _pinned(lambda: substrate.get_block_number(block_hash=block_hash)),
        f"{label} block number",
    )


def _head_time(substrate: Any, block_hash: str, label: str) -> float:
    raw = _pinned(
        lambda: substrate.query(
            module="Timestamp", storage_function="Now", params=[], block_hash=block_hash
        )
    )
    millis = _require_count(getattr(raw, "value", raw), f"{label} block timestamp")
    if millis == 0:
        raise ValueError(f"node returned a zero {label} block timestamp")
    return millis / 1000.0


def _state_nonce(substrate: Any, address: str, block_hash: str, label: str) -> int:
    raw = _pinned(
        lambda: substrate.query(
            module="System",
            storage_function="Account",
            params=[address],
            block_hash=block_hash,
        )
    )
    value = getattr(raw, "value", raw)
    if not isinstance(value, Mapping):
        raise ValueError(f"System.Account at the {label} head is not a mapping")
    return _require_count(value.get("nonce"), f"state nonce at the {label} head")


def retry_views(read_and_check: Callable[[], Any]) -> Any:
    """Read and check a view up to `VIEW_ATTEMPTS` times, each from a fresh head.

    A stale or incoherent view is read again: the head may have come from a node
    that is behind while the next answer comes from one that is not. The last
    refusal is raised unchanged, so the caller still fails closed. A view that
    failed on a timeout is not read again, and no new view starts once
    `VIEW_RETRY_BUDGET_SECONDS` have passed.
    """
    started = time.monotonic()
    for attempt in range(1, VIEW_ATTEMPTS + 1):
        try:
            return read_and_check()
        except ChainViewStale as exc:
            if (
                attempt == VIEW_ATTEMPTS
                or is_timeout(exc.__cause__)
                or time.monotonic() - started >= VIEW_RETRY_BUDGET_SECONDS
            ):
                raise
    raise AssertionError("unreachable")


def read_fresh_chain_view(
    substrate: Any, policy: "SigningGuardPolicy", *, clock: Callable[[], float] = time.time
) -> "ChainView":
    """A chain view that passed its check, after bounded re-reads; else the refusal."""

    def read_and_check() -> ChainView:
        view = read_chain_view(substrate, clock=clock, policy=policy)
        check_chain_view(view, policy)
        return view

    return retry_views(read_and_check)


def _unreadable(what: str, exc: BaseException) -> ChainViewStale:
    return ChainViewStale(
        "view_unreadable",
        f"{what} could not be read at pinned block hashes, so its age is unknown: "
        f"{type(exc).__name__}: {exc}",
    )


def _dated_head(
    read_hash: Callable[[], Any],
    substrate: Any,
    label: str,
    clock: Callable[[], float],
    max_age: float | None,
) -> tuple[str, int, float]:
    """One head with its number and time; re-asked while it is older than `max_age`.

    A head read is not pinned to anything, so the node that answers decides how old
    it is. When the answer is too old, the same question is asked again (another
    node may answer) and the highest head seen is kept. Still old after
    `PINNED_READ_ATTEMPTS`: it is returned as it is and the check refuses it.
    """
    newest: tuple[str, int, float] | None = None
    for _ in range(PINNED_READ_ATTEMPTS if max_age is not None else 1):
        block_hash = _require_hash(read_hash(), label)
        head = (
            block_hash,
            _head_number(substrate, block_hash, label),
            _head_time(substrate, block_hash, label),
        )
        if newest is None or head[1] > newest[1]:
            newest = head
        if max_age is None or float(clock()) - newest[2] <= max_age:
            break
    assert newest is not None
    return newest


def read_chain_view(
    substrate: Any,
    *,
    clock: Callable[[], float] = time.time,
    policy: "SigningGuardPolicy | None" = None,
) -> ChainView:
    """Read both heads and date them, every read after the first pinned to a hash.

    A backend that does not know a hash another backend just named fails the read
    (after it has been asked again, see `_pinned`). That failure is reported as
    `ChainViewStale("view_unreadable")`: the view could not be shown to be recent,
    which is all a caller needs to know to hold. With a `policy`, a head older than
    its limit is asked for again before it is accepted as the answer.
    """
    try:
        best_hash, best_block, best_time = _dated_head(
            substrate.get_chain_head,
            substrate,
            "best",
            clock,
            None if policy is None else policy.max_best_head_age_seconds,
        )
        finalized_hash, finalized_block, finalized_time = _dated_head(
            substrate.get_chain_finalised_head,
            substrate,
            "finalized",
            clock,
            None if policy is None else policy.max_finalized_head_age_seconds,
        )
        view = ChainView(
            best_hash=best_hash,
            best_block=best_block,
            best_time=best_time,
            finalized_hash=finalized_hash,
            finalized_block=finalized_block,
            finalized_time=finalized_time,
            observed_at=float(clock()),
        )
    except ChainViewStale:
        raise
    except Exception as exc:  # noqa: BLE001 - an unreadable view is never signed from
        raise _unreadable("the chain view", exc) from exc
    return view


def read_signing_view(
    substrate: Any,
    address: str,
    *,
    clock: Callable[[], float] = time.time,
    next_index: Callable[[str], Any] | None = None,
    policy: "SigningGuardPolicy | None" = None,
) -> SigningView:
    """Read the chain view and one account's nonce facts at the same two hashes.

    `next_index` is the node's own `account_nextIndex` reader. It defaults to the
    substrate's method; the installed guard passes the ORIGINAL method, because the
    substrate's attribute is by then the guarded one.
    """
    chain = read_chain_view(substrate, clock=clock, policy=policy)
    reader = next_index if next_index is not None else substrate.get_account_next_index
    try:
        return SigningView(
            chain=chain,
            address=address,
            state_nonce_best=_state_nonce(substrate, address, chain.best_hash, "best"),
            state_nonce_finalized=_state_nonce(
                substrate, address, chain.finalized_hash, "finalized"
            ),
            pool_index=_require_count(reader(address), "account next index"),
        )
    except ChainViewStale:
        raise
    except Exception as exc:  # noqa: BLE001 - an unreadable nonce is never guessed
        raise _unreadable("the account nonce", exc) from exc


# --------------------------------------------------------------------------------------
# Checking.
# --------------------------------------------------------------------------------------


def check_chain_view(view: ChainView, policy: SigningGuardPolicy) -> None:
    """Raise `ChainViewStale`, with the numbers, unless both heads are recent."""
    fields = view.as_fields()
    best_age = view.best_age_seconds
    finalized_age = view.finalized_age_seconds
    if best_age < -MAX_HEAD_FUTURE_SECONDS or finalized_age < -MAX_HEAD_FUTURE_SECONDS:
        raise ChainViewStale(
            "head_in_future",
            f"chain head is dated ahead of this host's clock (best head "
            f"{view.best_block} by {-best_age:.1f}s, finalized head "
            f"{view.finalized_block} by {-finalized_age:.1f}s; allowed "
            f"{MAX_HEAD_FUTURE_SECONDS:g}s): check the host clock, then the endpoint",
            fields,
        )
    if view.finalized_block > view.best_block:
        raise ChainViewStale(
            "finalized_above_best",
            f"finalized head {view.finalized_block} is above best head "
            f"{view.best_block}: the two answers are not from one chain view",
            fields,
        )
    if best_age > policy.max_best_head_age_seconds:
        raise ChainViewStale(
            "best_head_stale",
            f"best head {view.best_block} is {best_age:.1f}s old "
            f"(limit {policy.max_best_head_age_seconds:g}s)" + _CLOCK_HINT,
            fields,
        )
    if finalized_age > policy.max_finalized_head_age_seconds:
        raise ChainViewStale(
            "finalized_head_stale",
            f"finalized head {view.finalized_block} is {finalized_age:.1f}s old "
            f"(limit {policy.max_finalized_head_age_seconds:g}s)" + _CLOCK_HINT,
            fields,
        )


def check_signing_view(view: SigningView, policy: SigningGuardPolicy) -> None:
    """Chain-view checks plus the nonce rules; raises unless it is safe to sign."""
    check_chain_view(view.chain, policy)
    fields = view.as_fields()
    if view.state_nonce_best < view.state_nonce_finalized:
        raise NonceViewIncoherent(
            "nonce_incoherent",
            f"state nonce at best head {view.chain.best_block} is "
            f"{view.state_nonce_best}, below {view.state_nonce_finalized} at "
            f"finalized head {view.chain.finalized_block}: a nonce never goes down",
            fields,
        )
    if view.pool_index > view.state_nonce_best + MAX_POOL_NONCE_LEAD:
        raise NonceViewIncoherent(
            "nonce_incoherent",
            f"account next index {view.pool_index} is more than "
            f"{MAX_POOL_NONCE_LEAD} above state nonce {view.state_nonce_best} at "
            f"best head {view.chain.best_block}",
            fields,
        )


# --------------------------------------------------------------------------------------
# Installing.
# --------------------------------------------------------------------------------------


def substrate_method(substrate: Any, name: str) -> Any:
    """The library's own method behind a retry wrapper, when one is installed.

    With fallback endpoints the pinned SDK builds a failover substrate that swaps
    its public methods for `(*args, **kwargs)` wrappers and keeps the originals in
    `_original_methods`. Inspecting a wrapper finds no parameter names, so every
    shape check must look at the original.
    """
    originals = getattr(substrate, "_original_methods", None)
    if isinstance(originals, Mapping) and callable(originals.get(name)):
        return originals[name]
    return getattr(substrate, name, None)


_SEAM = (
    ("get_chain_head", ()),
    ("get_chain_finalised_head", ()),
    ("get_block_number", ("block_hash",)),
    # Called with the height as its one positional argument (the pinned library
    # names it `block_id`, its predecessor `block_number`).
    ("get_block_hash", ()),
    ("query", ("module", "storage_function", "params", "block_hash")),
    ("get_account_next_index", ("account_address",)),
    ("create_signed_extrinsic", ("call", "keypair", "era", "nonce")),
)


def signing_seam_problems(substrate: Any) -> list[str]:
    """What stops the guard from wrapping this substrate object or class.

    Used at startup on the live instance and at image build on the pinned class,
    so a library whose signing surface moved fails loudly in both places.
    """
    problems: list[str] = []
    for name, params in _SEAM:
        method = substrate_method(substrate, name)
        if not callable(method):
            problems.append(f"SubstrateInterface.{name} is missing")
            continue
        try:
            names = set(inspect.signature(method).parameters)
        except (TypeError, ValueError) as exc:
            problems.append(f"cannot inspect SubstrateInterface.{name}: {exc}")
            continue
        missing = [param for param in params if param not in names]
        if missing:
            problems.append(f"SubstrateInterface.{name} lacks {', '.join(missing)}")
    return problems


class SigningGuard:
    """The two guarded methods installed on one substrate instance."""

    def __init__(
        self,
        substrate: Any,
        *,
        policy: SigningGuardPolicy,
        clock: Callable[[], float],
        log: Any,
        next_index: Callable[[str], Any],
        create: Callable[..., Any],
    ) -> None:
        self._substrate = substrate
        self._policy = policy
        self._clock = clock
        self._log = log
        self._next_index = next_index
        self._create = create
        #: The view behind the most recent signature, for the caller's evidence.
        self.last_view: SigningView | None = None
        self.refusals = 0
        #: Extrinsics this guard has signed. A write during which this did not move
        #: produced no signed bytes, so it cannot have sent any.
        self.signatures = 0
        #: Views read again before one passed (or the refusal stood).
        self.view_retries = 0
        #: The view just checked for the nonce reader, kept for the signature that
        #: follows it: (address, view, local clock).
        self._handoff: tuple[str, SigningView, float] | None = None
        self.last_signed: dict[str, Any] | None = None

    @property
    def policy(self) -> SigningGuardPolicy:
        return self._policy

    def _checked_view(self, address: str) -> SigningView:
        def read_and_check() -> SigningView:
            try:
                view = read_signing_view(
                    self._substrate,
                    address,
                    clock=self._clock,
                    next_index=self._next_index,
                    policy=self._policy,
                )
                check_signing_view(view, self._policy)
            except ChainViewStale:
                self.view_retries += 1
                raise
            return view

        try:
            view = retry_views(read_and_check)
        except ChainViewStale as exc:
            self.view_retries -= 1  # the last one was the refusal, not a retry
            self._refused(exc)
            raise
        if view.pool_index < view.state_nonce_best:
            # The pool answer came from a backend behind the state we pinned. The
            # state nonce is used; say so, because this is the fault that used to
            # lose extrinsics silently.
            self._log.error(
                "account next index is below the state nonce at the best head; "
                "signing with the state nonce",
                extra={"fields": view.as_fields()},
            )
        return view

    def _refused(self, exc: ChainViewStale) -> None:
        self.refusals += 1
        self._log.error(
            "refusing to sign: the chain view is stale or incoherent; nothing was "
            "signed or sent",
            extra={"fields": {"reason": exc.reason, "error": str(exc), **exc.fields}},
        )

    def account_next_index(self, account_address: str) -> int:
        """Replacement for `get_account_next_index`: the guarded nonce.

        The checked view is kept for the signature that follows it, so a weight
        commit (nonce read, then signature) costs one view, and the nonce that is
        signed is the one this view chose.
        """
        view = self._checked_view(account_address)
        self._handoff = (str(account_address), view, float(self._clock()))
        return view.nonce

    def _view_for_signature(self, address: str, nonce: int | None) -> SigningView:
        handoff, self._handoff = self._handoff, None  # used once, or not at all
        if handoff is not None and nonce is not None:
            kept_address, view, kept_at = handoff
            age = float(self._clock()) - kept_at
            if (
                kept_address == address
                and nonce == view.nonce
                and 0.0 <= age <= VIEW_REUSE_SECONDS
            ):
                return view
        return self._checked_view(address)

    def create_signed_extrinsic(
        self,
        call: Any,
        keypair: Any,
        era: Any = None,
        nonce: int | None = None,
        tip: int = 0,
        tip_asset_id: int | None = None,
        signature: Any = None,
    ) -> Any:
        """Replacement for `create_signed_extrinsic`: check the view, then sign."""
        if nonce is not None and (isinstance(nonce, bool) or not isinstance(nonce, int)):
            raise TypeError(f"extrinsic nonce must be an integer, got {nonce!r}")
        view = self._view_for_signature(str(keypair.ss58_address), nonce)
        if nonce is None:
            nonce = view.nonce
        elif view.state_nonce_best <= nonce < view.nonce:
            # The pool already holds an extrinsic of ours with this nonce. Signing
            # it again would compete with that one; take the next free nonce.
            self._log.error(
                "caller nonce is already taken in the pool; signing with the next "
                "free nonce",
                extra={"fields": {"caller_nonce": nonce, **view.as_fields()}},
            )
            nonce = view.nonce
        elif nonce < view.state_nonce_best:
            exc = NonceViewIncoherent(
                "nonce_below_state",
                f"caller nonce {nonce} is below state nonce {view.state_nonce_best} "
                f"at best head {view.chain.best_block}: it can never be included",
                view.as_fields(),
            )
            self._refused(exc)
            raise exc
        if isinstance(era, dict) and "current" not in era and "phase" not in era:
            # Count the mortal era from the finalized block this view verified, not
            # from a second, unverified finalized-head read inside the library.
            era = {**era, "current": view.chain.finalized_block}
            self._require_library_agrees_on_finalized(view)
        self._require_still_fresh(view)
        try:
            extrinsic = self._create(
                call=call,
                keypair=keypair,
                era=era,
                nonce=nonce,
                tip=tip,
                tip_asset_id=tip_asset_id,
                signature=signature,
            )
        except ChainViewStale:
            raise
        except Exception as exc:  # noqa: BLE001 - no extrinsic exists yet
            # The library signer makes reads of its own (runtime, era block hash)
            # and can lose its socket. Whatever went wrong, no extrinsic came back,
            # so nothing can be sent: say so in the type.
            failure = NothingSigned(
                "signing_failed",
                "the signer failed before producing an extrinsic, so nothing was "
                f"signed or sent: {type(exc).__name__}: {exc}",
                view.as_fields(),
            )
            self._refused(failure)
            raise failure from exc
        self.signatures += 1
        self.last_view = view
        try:
            signed_hash = "0x" + bytes(extrinsic.extrinsic_hash).hex()
        except Exception:  # noqa: BLE001 - a hash is evidence, not a precondition
            signed_hash = None
        #: What was just signed: its hash, its nonce and both heads of the view it
        #: was signed from. Lets a caller look for exactly this extrinsic. A search
        #: for it starts after `finalized_block`: the best head was read before
        #: signing and may sit on a fork that loses, so a block at or below its
        #: height can still come to hold the extrinsic; a finalized block cannot.
        self.last_signed = {
            "hash": signed_hash,
            "nonce": nonce,
            "best_block": view.chain.best_block,
            "finalized_block": view.chain.finalized_block,
            "address": str(keypair.ss58_address),
        }
        return extrinsic

    def _require_library_agrees_on_finalized(self, view: SigningView) -> None:
        """Refuse unless the library maps the finalized height to the view's hash.

        The library signs a mortal era over the hash it resolves itself, by block
        number, from a cache of its own. The view only vouches for the hashes it
        pinned. If the library's hash for the view's finalized height is not the
        view's finalized hash, the two are not looking at one chain, and an era
        signed over the library's answer could be dead on arrival.
        """
        height = view.chain.finalized_block
        try:
            resolved = self._substrate.get_block_hash(height)
        except Exception as exc:  # noqa: BLE001 - an unreadable hash is never signed over
            refusal = _unreadable("the era block hash", exc)
            self._refused(refusal)
            raise refusal from exc
        if resolved != view.chain.finalized_hash:
            refusal = ChainViewStale(
                "era_block_mismatch",
                f"the library resolves finalized block {height} to another hash than "
                "the one this view verified: the era would be counted on a "
                "different chain view",
                view.as_fields(),
            )
            self._refused(refusal)
            raise refusal

    def _require_still_fresh(self, view: SigningView) -> None:
        """Check both head ages again, against the clock as it is right now.

        A view is dated when its heads have been read. The nonce and pool reads
        come after that, a reused view was read for an earlier call, and any of
        those reads can be slow. The limits are about the moment of signing, so
        they are applied once more here, immediately before the signer runs.
        """
        aged = replace(view.chain, observed_at=float(self._clock()))
        try:
            check_chain_view(aged, self._policy)
        except ChainViewStale as exc:
            self._refused(exc)
            raise


def install_signing_guards(
    substrate: Any,
    *,
    policy: SigningGuardPolicy,
    clock: Callable[[], float] = time.time,
    log: Any,
) -> SigningGuard:
    """Replace the nonce reader and the signer on this ONE substrate instance.

    Every production submitter reaches `substrate.create_signed_extrinsic`, and the
    SDK reads `substrate.get_account_next_index` itself for weight commits, so both
    are replaced. They are instance attributes (the pinned failover substrate
    installs its own wrappers the same way), so other instances are untouched and a
    failover inside the library keeps them.
    """
    problems = signing_seam_problems(substrate)
    if problems:
        raise RuntimeError(
            "cannot install the signing-view guard on this substrate: "
            + "; ".join(problems)
        )
    guard = SigningGuard(
        substrate,
        policy=policy,
        clock=clock,
        log=log,
        next_index=substrate.get_account_next_index,
        create=substrate.create_signed_extrinsic,
    )
    substrate.get_account_next_index = guard.account_next_index
    substrate.create_signed_extrinsic = guard.create_signed_extrinsic
    return guard
