"""The listening round of a dubbing competition: finalists, the plan, the votes, the podium.

A dubbing competition's automatic score sets the floors and picks the finalists; the order
among the finalists is to come from people listening. This module holds the whole rule as
pure functions over plain data. It is dependency-light (pydantic and the standard
library), reads no file and knows no chain, orchestrator or store.

**Its callers.** The orchestrator builds a competition's plan with it
(``vidaio/competition/orchestrator/listening_stage.py``), the epoch evidence and the
auditor derive the paid result's order from the published plan and votes with it
(:func:`listening_places`, through ``economic_result.derive_competition_economics``),
and the operator's commands (``scripts/competition_operator.py dubbing listening-*``)
make the listeners' packs and the votes file. The track stays switched off
(``competition.dubbing_enabled``) until that path has been reviewed independently.

The round, in order:

1. **Finalists** (:func:`select_finalists`). The top ``finalists`` entries by the
   automatic final score among those that clear the competition's floor
   (``result_rules.podium_min_score``), in the order every result has today: score, then
   hotkey, then uid, **among the entries the result will hold** (:func:`surviving_entries`:
   in uid order, the first of each coldkey, repository account, source tree and output,
   as the result's deduplication keeps them), so one miner cannot fill the round with its
   own voices and no seat goes to an entry the result drops. Everybody else is ranked
   below the finalists by the automatic score.
2. **The items heard** (:func:`draw_items`). Every item of the competition, unless the
   manifest's ``dubbing.listening.items_per_language`` asks for a draw: then that many
   items per target language, and a language with that many items or fewer is heard
   whole. The draw takes, in each language, the items whose
   ``sha256(seed || item_commitment)`` (the seed's 32 bytes, then the commitment's 32
   bytes) is lowest; the plan lists the drawn items in item order and records the draw
   (:class:`PlanDraw`).

   **The seed** is the hash of one chain block, fixed by anchored data alone: the first
   block whose timestamp is at or after the manifest's ``end_time`` less its
   ``window_hours`` (:func:`draw_instant`; both values are in the manifest digest
   anchored before enrollment, and the manifest is refused at creation unless that
   instant is at or after its ``finalization_time``, when entries are closed). Why
   nobody can choose it: the height does not depend on when anybody acts (not on when
   the plan is built, the census read or scoring closed), the hash of a block cannot be
   known before the block is produced, and anyone with the chain can hold a plan to it:
   the plan's block has the plan's hash, a timestamp at or after the instant, and the
   block before it a timestamp before the instant, so there is exactly one block a plan
   can use (``listening_evidence.verify_draw_on_chain``, run by the epoch evidence, the
   authority and the auditor). The plan is built only once that block is finalized, and
   a drawn round takes its votes until ``window_hours`` after the later of the close of
   scoring and that instant (``listening_round.listening_deadline``), which never moves
   the competition's completion. The seed is unknown until the automatic scores are
   fixed when scoring closes before the instant, that is when ``end_time`` lies at least
   ``window_hours`` after the close of scoring. Creation refuses a schedule that leaves
   less than ``competition.listening_draw_min_scoring_hours`` between
   ``finalization_time`` and the instant; a scoring that closes later all the same has
   run its last part with the draw known (the entries were closed by then), and the
   plan's event records it. The chain's own block authors are trusted here as for every
   other beacon of the subnet.
3. **The plan** (:class:`ListeningPlan`), fixed before anybody listens: the finalists,
   the items heard, **the listeners** (their pseudonyms, and so their number), and for every
   (finalist, item) the digest of the finished mix the listeners hear and of its record,
   or why there is none. The plan commits to a **label secret**
   (:func:`label_commitment`): each listener hears the finalists of an item under labels
   shuffled by that secret (:func:`blind_labels`), so no label tells an entry, and the
   shuffle can be checked once the secret is revealed with the votes.
4. **The votes** (:class:`ListeningVotes`): one canonical file with the plan's digest,
   the revealed secret, and one ballot per (listener, item) with a score from 1 to 5 for
   every finalist heard on every aspect. Only the plan's listeners can vote. It is
   registered once and never corrected. :func:`votes_problems` says what is wrong with a
   file.
5. **The podium** (:func:`podium`), from the plan and the votes alone, in exact
   arithmetic:

   * **A listener counts whole or not at all.** A listener counts when their ballots
     score every finalist heard on every item on every aspect. One missing score
     anywhere takes that listener out of the round entirely: nobody can vote on the
     items they like and leave the others.
   * **No item is dropped.** With fewer counting listeners than ``min_listeners`` (at
     least 3) the round is void; otherwise every item of the plan counts, with every
     counting listener.
   * Inside a ballot, an entry's value on an aspect is the share of the other finalists
     it beats there (a tie counts half), and its ballot value is the mean of that over
     the aspects. Only the order a listener gives matters: a listener who uses the
     scale differently weighs the same as any other. A finalist with no mix on the item
     (its track could not be mixed) is beaten there by every finalist that has one.
   * An item's value for an entry is the **median** of its ballot values over the
     counting listeners, so one listener cannot move it far.
   * An entry's listening score is the mean of its item values. Finalists are placed by
     it, highest first; a tie goes to the higher automatic score, then to the order of
     today.
   * A void round (too few counting listeners, or no votes at all) leaves the automatic
     order among the finalists standing, and the outcome says so.

A finalist that is no longer in the result when it is made (deduplicated, or gone from
the subnet) is skipped; the others keep their order and nobody is brought into the round
afterwards (:func:`placing`).

**What no rule here can give.** The organiser's listeners are the organiser's: whoever
holds the votes can always withhold them and let the automatic order stand, and nothing
shows that the votes are honest. And the round is blind only so far: a voice is
recognisable from one item to the next, so a listener who has placed an entry once can
know it again under another letter.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from typing import Any, Collection, Iterable, Literal, Mapping, Sequence

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

__all__ = [
    "LABELS",
    "LISTENER_PATTERN",
    "PLAN_SCHEMA",
    "SCORE_MAX",
    "SCORE_MIN",
    "VOTES_SCHEMA",
    "Ballot",
    "Finalist",
    "ItemTally",
    "ListeningError",
    "ListeningPlan",
    "ListeningResult",
    "ListeningVotes",
    "PlanDraw",
    "PlanItem",
    "PlanMix",
    "Standing",
    "automatic_order",
    "ballot_template",
    "ballot_value",
    "blind_labels",
    "draw_instant",
    "draw_items",
    "draw_key",
    "draw_problems",
    "items_heard",
    "label_commitment",
    "listening_places",
    "load_plan",
    "load_votes",
    "placing",
    "plan_identity_problems",
    "plan_problems",
    "podium",
    "read_ballot",
    "select_finalists",
    "surviving_entries",
    "votes_problems",
]

PLAN_SCHEMA = "vidaio-dubbing-listening-plan/1"
VOTES_SCHEMA = "vidaio-dubbing-listening-votes/1"
#: A listener gives every finalist a whole number from 1 (worst) to 5 (best) per aspect.
SCORE_MIN, SCORE_MAX = 1, 5
#: The labels finalists are heard under: one letter each, so at most 26 finalists.
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
#: A listener is named by a pseudonym: who the person is stays with the organiser.
LISTENER_PATTERN = r"[A-Za-z0-9_-]{1,32}"
#: the fewest counting listeners a round can be decided by: under three a median is
#: one listener's word, or the mean of two
MIN_LISTENERS_FLOOR = 3

_SHA256 = r"^[0-9a-f]{64}$"
_ASPECT = r"^[a-z][a-z0-9_]{1,23}$"
_SECRET = r"^[0-9a-f]{64}$"
_LISTENER_RE = re.compile(LISTENER_PATTERN)


class ListeningError(ValueError):
    """A plan or a votes file that cannot be read as one."""


def _canonical(obj: Any) -> bytes:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


# --- finalists ------------------------------------------------------------------------


class Finalist(BaseModel):
    """An entry the finalists are chosen from, with the automatic final score that brought
    it there (the mean of its item scores with the speed term: what every result ranks
    by). A plan lists every such entry (its candidates) and the finalists among them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hotkey: str = Field(min_length=1)
    #: the entry's uid and the miner identity it belongs to (one finalist per coldkey),
    #: as registered when the plan was made; both ``None`` for an entry that was not
    #: registered then, which is listed as a candidate and can never be a finalist
    uid: int | None = Field(ge=0)
    coldkey: str | None = Field(min_length=1)
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    #: the entry's score packets, one per item in item order: what lets anyone compute
    #: ``score`` again from the published packets (a plan the validator makes has them;
    #: one made by hand from a list of scores may not, and cannot be paid on)
    packet_digests: tuple[str, ...] = ()
    #: the measured run time the score's speed term was computed from, when the rules
    #: carry one
    run_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    #: the audit bundles of those packets, one per item in item order: what ties each
    #: packet to this competition's manifest and item
    audit_bundle_digests: tuple[str, ...] = ()
    #: the entry's outputs, one per item in item order, and the repository account and
    #: source tree it was enrolled from: what the result's deduplication reads
    output_digests: tuple[str, ...] = ()
    repo_account: str | None = Field(default=None, min_length=1)
    tree_sha: str | None = Field(default=None, min_length=1)

    @field_validator("packet_digests", "audit_bundle_digests", "output_digests")
    @classmethod
    def _digests(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(re.fullmatch(_SHA256, digest) is None for digest in value):
            raise ValueError("digests are lowercase sha256 hex")
        return value

    @field_validator("packet_digests", "audit_bundle_digests")
    @classmethod
    def _distinct(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("an entry's packet and bundle digests are distinct")
        return value

    @model_validator(mode="after")
    def _registered_or_not(self) -> "Finalist":
        if (self.uid is None) != (self.coldkey is None):
            raise ValueError("an entry has a uid and a coldkey, or neither (not registered)")
        return self

    @property
    def registered(self) -> bool:
        return self.coldkey is not None


def _unique_identities(entries: Sequence[Finalist]) -> bool:
    uids = [e.uid for e in entries if e.uid is not None]
    return len({e.hotkey for e in entries}) == len(entries) and len(set(uids)) == len(uids)


def automatic_order(entries: Iterable[Finalist]) -> tuple[Finalist, ...]:
    """Entries in the order of every competition result: score, then hotkey, then uid."""
    return tuple(sorted(entries, key=lambda e: (-e.score, e.hotkey, -1 if e.uid is None else e.uid)))


def select_finalists(
    entries: Iterable[Finalist | Mapping[str, Any]],
    *,
    count: int,
    podium_min_score: float | None,
) -> tuple[Finalist, ...]:
    """The finalists: the first ``count`` entries in the automatic order among those that
    were registered, survive the result's deduplication as far as it can be known when
    the plan is made (:func:`surviving_entries`) and clear the floor.
    ``podium_min_score`` is the competition's anchored bar for a paid place (``None``:
    no bar); the comparison is the payment code's own (decimal, the bar included).

    So a seat goes only to an entry the result will hold: of several entries of one
    miner (coldkey), repository account, source tree or output, the one with the lowest
    uid, as the result's deduplication keeps it. A finalist the result still drops at
    the close (its advertised address, known only then, is another entry's) leaves its
    seat empty, and the round goes on with the others (:func:`placing`)."""
    if count < 1:
        raise ValueError("a listening round has at least one finalist seat")
    parsed = [e if isinstance(e, Finalist) else Finalist.model_validate(e) for e in entries]
    if not _unique_identities(parsed):
        raise ValueError("entries have unique hotkeys and uids")
    survivors = surviving_entries(parsed)
    parsed = [e for e in parsed if e.hotkey in survivors]
    if podium_min_score is not None:
        bar = Decimal(str(podium_min_score))
        parsed = [e for e in parsed if Decimal(str(e.score)) >= bar]
    return automatic_order(parsed)[:count]


def surviving_entries(entries: Sequence[Finalist]) -> frozenset[str]:
    """The registered entries the result's deduplication keeps, as far as it can be
    known when the plan is made: in uid order, the first entry of each coldkey, of each
    repository account, of each source tree and of each exact output matrix. (The
    result's deduplication also reads the advertised address at the close block; that
    is not known before.) An entry that was not registered is in no result."""
    seen_coldkeys: set[str] = set()
    seen_accounts: set[str] = set()
    seen_trees: set[str] = set()
    seen_outputs: set[tuple[str, ...]] = set()
    kept: set[str] = set()
    for entry in sorted((e for e in entries if e.registered), key=lambda e: e.uid):
        tree = None if entry.tree_sha is None else entry.tree_sha.lower()
        outputs = tuple(entry.output_digests)
        if (
            entry.coldkey in seen_coldkeys
            or (entry.repo_account is not None and entry.repo_account in seen_accounts)
            or (tree is not None and tree in seen_trees)
            or (outputs and outputs in seen_outputs)
        ):
            continue
        seen_coldkeys.add(str(entry.coldkey))
        if entry.repo_account is not None:
            seen_accounts.add(entry.repo_account)
        if tree is not None:
            seen_trees.add(tree)
        if outputs:
            seen_outputs.add(outputs)
        kept.add(entry.hotkey)
    return frozenset(kept)


# --- blind labels ---------------------------------------------------------------------


def label_commitment(secret: str) -> str:
    """What a plan states of its label secret before the votes reveal it."""
    if re.fullmatch(_SECRET, secret) is None:
        raise ValueError("a label secret is 32 bytes as lowercase hex")
    return hashlib.sha256(bytes.fromhex(secret)).hexdigest()


def blind_labels(
    secret: str, listener: str, item_index: int, hotkeys: Iterable[str]
) -> dict[str, str]:
    """{label: hotkey} for one listener on one item: the finalists heard there in an
    order only the secret gives, under the letters A, B, C and so on. Every listener
    and every item has its own shuffle, so a label means nothing across them."""
    if re.fullmatch(_SECRET, secret) is None:
        raise ValueError("a label secret is 32 bytes as lowercase hex")
    if _LISTENER_RE.fullmatch(listener) is None:
        raise ValueError(f"not a listener pseudonym: {listener!r}")
    names = set(hotkeys)
    if len(names) > len(LABELS):
        raise ValueError(f"at most {len(LABELS)} finalists can be labelled")

    def place(hotkey: str) -> bytes:
        text = "\x00".join((secret, listener, str(int(item_index)), hotkey))
        return hashlib.sha256(text.encode("utf-8")).digest()

    return {LABELS[n]: hotkey for n, hotkey in enumerate(sorted(names, key=place))}


# --- the items heard ------------------------------------------------------------------

#: An item as the draw reads it: (item_index, item_commitment, language).
DrawItem = tuple[int, str, str]


def draw_instant(end_time: datetime, window_hours: float) -> datetime:
    """The instant a round's draw block is fixed by (module docstring, step 2): the
    manifest's ``end_time`` less its ``window_hours``, in UTC. The draw block is the
    first chain block whose timestamp is at or after it."""
    if end_time.tzinfo is None or end_time.utcoffset() is None:
        raise ValueError("end_time is timezone-aware")
    return end_time.astimezone(timezone.utc) - timedelta(hours=float(window_hours))


def draw_key(seed: str, item_commitment: str) -> str:
    """An item's place in the draw: ``sha256(seed || item_commitment)`` over the 32 bytes
    of each, as hex. The lowest keys of a language are drawn."""
    if re.fullmatch(_SHA256, seed) is None:
        raise ValueError("a draw's seed is a block hash: 32 bytes as lowercase hex")
    if re.fullmatch(_SHA256, item_commitment) is None:
        raise ValueError("an item commitment is 32 bytes as lowercase hex")
    return hashlib.sha256(bytes.fromhex(seed) + bytes.fromhex(item_commitment)).hexdigest()


def draw_items(
    seed: str, items: Iterable[DrawItem], items_per_language: int | None
) -> tuple[DrawItem, ...]:
    """The items a round hears, from every item of the competition: all of them when
    ``items_per_language`` is ``None``; otherwise, in each language, the
    ``items_per_language`` items with the lowest :func:`draw_key` (all of a language
    that has no more). Always in item order. The same seed and items give the same
    draw anywhere."""
    listed = sorted(items)
    if len({index for index, _commitment, _language in listed}) != len(listed):
        raise ValueError("items are listed once each")
    if items_per_language is None:
        return tuple(listed)
    if items_per_language < 1:
        raise ValueError("a draw takes at least one item per language")
    by_language: dict[str, list[DrawItem]] = {}
    for item in listed:
        by_language.setdefault(item[2], []).append(item)
    chosen: list[DrawItem] = []
    for group in by_language.values():
        chosen += sorted(group, key=lambda item: draw_key(seed, item[1]))[:items_per_language]
    return tuple(sorted(chosen))


# --- the plan -------------------------------------------------------------------------


class PlanItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    item_index: int = Field(ge=0)
    item_commitment: str = Field(pattern=_SHA256)
    language: str = Field(min_length=2, max_length=16)


class PlanMix(BaseModel):
    """What the listeners hear of one finalist on one item: the finished mix, bound by
    its digest and its record's, or the reason there is none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hotkey: str = Field(min_length=1)
    item_index: int = Field(ge=0)
    mix_sha256: str | None = Field(default=None, pattern=_SHA256)
    record_sha256: str | None = Field(default=None, pattern=_SHA256)
    #: why the entry has no mix on this item (its track could not be mixed, or it
    #: returned none); such an entry is beaten there by every finalist that has one
    problem: str | None = Field(default=None, min_length=1, max_length=400)

    @model_validator(mode="after")
    def _a_mix_or_a_reason(self) -> "PlanMix":
        has_mix = self.mix_sha256 is not None and self.record_sha256 is not None
        if has_mix == (self.problem is not None) or (
            (self.mix_sha256 is None) != (self.record_sha256 is None)
        ):
            raise ValueError("a plan's mix has both digests, or a problem and neither")
        return self

    @property
    def heard(self) -> bool:
        return self.mix_sha256 is not None


class PlanDraw(BaseModel):
    """The draw of a round whose manifest hears some items per language (module
    docstring, step 2): how many, the instant that fixes the block, and the block. The
    seed is the block's hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: the manifest's ``dubbing.listening.items_per_language``
    items_per_language: int = Field(ge=1)
    #: the manifest's ``end_time`` less its ``window_hours`` (:func:`draw_instant`)
    at: AwareDatetime
    #: the first block whose timestamp is at or after ``at``
    block: int = Field(ge=0)
    #: that block's hash: the seed
    block_hash: str = Field(pattern=_SHA256)

    @field_validator("at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    @property
    def seed(self) -> str:
        return self.block_hash


def items_heard(items: Sequence[DrawItem], draw: PlanDraw | None) -> tuple[DrawItem, ...]:
    """What a plan with ``draw`` lists as its items, from every item of the competition
    in item order: all of them without a draw, :func:`draw_items` with one."""
    if draw is None:
        return tuple(items)
    return draw_items(draw.seed, items, draw.items_per_language)


class ListeningPlan(BaseModel):
    """Who is heard on what, fixed before anybody listens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_id: Literal["vidaio-dubbing-listening-plan/1"] = Field(default=PLAN_SCHEMA, alias="schema")
    competition_id: str = Field(min_length=1)
    #: the anchored manifest this plan belongs to (its digest)
    manifest_sha256: str = Field(pattern=_SHA256)
    #: what the listeners score, as the manifest names it
    aspects: tuple[str, ...] = Field(min_length=1)
    #: the finalists, in the automatic order
    finalists: tuple[Finalist, ...]
    #: every entry the finalists were chosen from, finalists included, in the automatic
    #: order, with the identity and the score each had when the plan was made. With
    #: them the choice of finalists can be made again by anyone (``select_finalists``)
    candidates: tuple[Finalist, ...] = ()
    #: the chain block whose registrations gave the candidates' uids and coldkeys
    census_block: int | None = Field(default=None, ge=0)
    #: the items heard, by index: every item of the competition, or the draw's
    items: tuple[PlanItem, ...] = Field(min_length=1)
    #: the draw, when the manifest hears some items per language; absent from the
    #: canonical bytes of a plan that hears every item
    draw: PlanDraw | None = None
    #: one per (finalist, item), finalists in their order inside each item
    mixes: tuple[PlanMix, ...]
    #: who listens (pseudonyms), fixed before any material is handed out
    listeners: tuple[str, ...]
    #: sha256 of the label secret (:func:`label_commitment`)
    label_commitment: str = Field(pattern=_SHA256)

    @field_validator("aspects")
    @classmethod
    def _aspect_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value) or any(re.fullmatch(_ASPECT, a) is None for a in value):
            raise ValueError("aspects are distinct lowercase names")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> "ListeningPlan":
        if len(self.finalists) > len(LABELS):
            raise ValueError(f"at most {len(LABELS)} finalists")
        if tuple(self.finalists) != automatic_order(self.finalists):
            raise ValueError("the finalists are listed in the automatic order")
        hotkeys = [f.hotkey for f in self.finalists]
        if not all(f.registered for f in self.finalists):
            raise ValueError("a finalist is a registered entry: it has a uid and a coldkey")
        if not _unique_identities(self.finalists):
            raise ValueError("finalists have unique hotkeys and uids")
        if len({f.coldkey for f in self.finalists}) != len(hotkeys):
            raise ValueError("there is one finalist per coldkey")
        if self.candidates:
            if tuple(self.candidates) != automatic_order(self.candidates):
                raise ValueError("the candidates are listed in the automatic order")
            if not _unique_identities(self.candidates):
                raise ValueError("candidates have unique hotkeys and uids")
            if any(finalist not in self.candidates for finalist in self.finalists):
                raise ValueError("every finalist is one of the candidates, as listed there")
        if any(_LISTENER_RE.fullmatch(name) is None for name in self.listeners):
            raise ValueError("a listener is named by a pseudonym of letters, digits, - and _")
        if list(self.listeners) != sorted(set(self.listeners)):
            raise ValueError("the listeners are listed once each, in order")
        indices = [item.item_index for item in self.items]
        if indices != sorted(set(indices)):
            raise ValueError("the items are listed once each, by index")
        if self.draw is not None:
            per_language: dict[str, int] = {}
            for item in self.items:
                per_language[item.language] = per_language.get(item.language, 0) + 1
            if max(per_language.values()) > self.draw.items_per_language:
                raise ValueError("a drawn plan hears at most items_per_language items per language")
        wanted = [(index, hotkey) for index in indices for hotkey in hotkeys]
        if [(mix.item_index, mix.hotkey) for mix in self.mixes] != wanted:
            raise ValueError("the plan has one mix per finalist and item, items first")
        return self

    def canonical_bytes(self) -> bytes:
        doc = self.model_dump(mode="json", by_alias=True)
        if doc["draw"] is None:
            # a plan that hears every item is the very bytes it was before draws existed
            del doc["draw"]
        return _canonical(doc)

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def heard(self, item_index: int) -> tuple[str, ...]:
        """The finalists that have a mix on an item, in the finalists' order."""
        return tuple(m.hotkey for m in self.mixes if m.item_index == item_index and m.heard)

    def heard_items(self) -> tuple[int, ...]:
        """The items on which at least one finalist can be heard."""
        return tuple(item.item_index for item in self.items if self.heard(item.item_index))


def _load(model: type[BaseModel], data: bytes, what: str) -> Any:
    try:
        doc = json.loads(data)
        parsed = model.model_validate(doc)
    except (ValueError, ValidationError) as exc:
        raise ListeningError(f"not a {what}: {exc}") from exc
    if parsed.canonical_bytes() != data:
        raise ListeningError(f"the {what} is not in its canonical form")
    return parsed


def load_plan(data: bytes) -> ListeningPlan:
    """A plan from its canonical bytes (any other spelling is refused: the digest of a
    plan is the digest of these bytes)."""
    return _load(ListeningPlan, data, "listening plan")


def plan_problems(
    plan: ListeningPlan,
    *,
    competition_id: str,
    manifest_sha256: str,
    aspects: Sequence[str],
    finalist_seats: int,
    min_listeners: int,
    item_commitments: Sequence[str],
    languages: Sequence[str],
    finalists: Sequence[Finalist] | None = None,
    items_per_language: int | None = None,
    draw_at: datetime | None = None,
) -> list[str]:
    """What is wrong with a plan against the competition it claims; empty when it fits.
    ``finalists`` (from :func:`select_finalists` over the automatic scores) is compared
    when given. ``items_per_language`` and ``draw_at`` are the manifest's draw (both
    ``None``: every item is heard); the plan's items are held to the draw its block
    gives, not its block to the chain (``listening_evidence.verify_draw_on_chain``)."""
    problems: list[str] = []
    if plan.competition_id != competition_id:
        problems.append("the plan is of another competition")
    if plan.manifest_sha256 != manifest_sha256:
        problems.append("the plan is of another manifest")
    if tuple(plan.aspects) != tuple(aspects):
        problems.append("the plan's aspects are not the manifest's")
    if len(plan.finalists) > finalist_seats:
        problems.append(f"the plan has {len(plan.finalists)} finalists, the manifest allows {finalist_seats}")
    if len(plan.listeners) < min_listeners:
        problems.append(
            f"the plan names {len(plan.listeners)} listeners, the manifest needs at least {min_listeners}"
        )
    every = [
        (index, commitment, language)
        for index, (commitment, language) in enumerate(zip(item_commitments, languages, strict=True))
    ]
    problems += draw_problems(plan, items_per_language=items_per_language, draw_at=draw_at)
    listed = [(i.item_index, i.item_commitment, i.language) for i in plan.items]
    if plan.draw is None and listed != every:
        problems.append("the plan's items are not every item of the manifest, in order")
    elif plan.draw is not None and listed != list(items_heard(every, plan.draw)):
        problems.append("the plan's items are not the manifest's items its draw's block gives")
    if finalists is not None and tuple(finalists) != tuple(plan.finalists):
        problems.append("the plan's finalists are not the ones the automatic scores give")
    return problems


def draw_problems(
    plan: ListeningPlan, *, items_per_language: int | None, draw_at: datetime | None
) -> list[str]:
    """Where a plan's draw is not the one its manifest states: a draw exactly when the
    manifest has ``items_per_language``, with that number, fixed at the manifest's
    instant (:func:`draw_instant`, given as ``draw_at``). Empty when it fits. Whether
    the plan's items are the draw, and its block the chain's, is checked elsewhere."""
    draw = plan.draw
    if items_per_language is None:
        return [] if draw is None else ["the plan draws its items and the manifest hears every item"]
    if draw is None:
        return [f"the manifest draws {items_per_language} items per language and the plan does not"]
    problems = []
    if draw.items_per_language != items_per_language:
        problems.append(
            f"the plan draws {draw.items_per_language} items per language, the manifest "
            f"{items_per_language}"
        )
    if draw_at is None or draw.at != draw_at:
        problems.append(
            "the plan's draw is not fixed at the manifest's instant (end_time less window_hours)"
        )
    return problems


# --- the votes ------------------------------------------------------------------------


class Ballot(BaseModel):
    """One listener on one item: {entry's hotkey: {aspect: score}}. Scores that are
    missing make the ballot partial; the podium leaves a partial ballot out whole."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    listener: str = Field(pattern=f"^{LISTENER_PATTERN}$")
    item_index: int = Field(ge=0)
    scores: dict[str, dict[str, StrictInt]]

    @field_validator("scores")
    @classmethod
    def _in_range(cls, value: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
        for hotkey, by_aspect in value.items():
            for aspect, score in by_aspect.items():
                if not SCORE_MIN <= score <= SCORE_MAX:
                    raise ValueError(
                        f"{hotkey} {aspect}: a score is a whole number from {SCORE_MIN} to {SCORE_MAX}"
                    )
        return {hotkey: dict(sorted(by.items())) for hotkey, by in sorted(value.items())}


class ListeningVotes(BaseModel):
    """Everything the listeners said, in one file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_id: Literal["vidaio-dubbing-listening-votes/1"] = Field(default=VOTES_SCHEMA, alias="schema")
    competition_id: str = Field(min_length=1)
    #: the plan these votes are on (:meth:`ListeningPlan.digest`)
    plan_sha256: str = Field(pattern=_SHA256)
    #: the label secret, revealed: it opens the plan's commitment
    label_secret: str = Field(pattern=_SECRET)
    aspects: tuple[str, ...] = Field(min_length=1)
    listeners: tuple[str, ...]
    #: sorted by listener, then item
    ballots: tuple[Ballot, ...]

    @model_validator(mode="after")
    def _ordered(self) -> "ListeningVotes":
        if any(_LISTENER_RE.fullmatch(name) is None for name in self.listeners):
            raise ValueError("a listener is named by a pseudonym of letters, digits, - and _")
        if list(self.listeners) != sorted(set(self.listeners)):
            raise ValueError("the listeners are listed once each, in order")
        keys = [(b.listener, b.item_index) for b in self.ballots]
        if keys != sorted(set(keys)):
            raise ValueError("the ballots are listed once each, by listener and item")
        return self

    def canonical_bytes(self) -> bytes:
        return _canonical(self.model_dump(mode="json", by_alias=True))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def load_votes(data: bytes) -> ListeningVotes:
    """A votes file from its canonical bytes."""
    return _load(ListeningVotes, data, "votes file")


def votes_problems(plan: ListeningPlan, votes: ListeningVotes) -> list[str]:
    """Why a votes file cannot be registered on a plan; empty when it can.

    A partial ballot is not a problem here (the podium leaves it out), and neither is
    a round with too few listeners (it is void): both are outcomes, stated by
    :func:`podium`. What is refused is a file that is not about this plan, or says
    something the plan gives no place for."""
    problems: list[str] = []
    if votes.competition_id != plan.competition_id:
        problems.append("the votes are of another competition")
    if votes.plan_sha256 != plan.digest():
        problems.append("the votes are on another plan")
    if label_commitment(votes.label_secret) != plan.label_commitment:
        problems.append("the label secret does not open the plan's commitment")
    if tuple(votes.aspects) != tuple(plan.aspects):
        problems.append("the votes' aspects are not the plan's")
    strangers = sorted(set(votes.listeners) - set(plan.listeners))
    if strangers:
        problems.append(f"not listeners of the plan: {', '.join(strangers)}")
    listeners = set(votes.listeners)
    items = {item.item_index for item in plan.items}
    aspects = set(plan.aspects)
    for ballot in votes.ballots:
        where = f"{ballot.listener}, item {ballot.item_index}"
        if ballot.listener not in listeners:
            problems.append(f"{where}: the listener is not in the file's list")
        if ballot.item_index not in items:
            problems.append(f"{where}: the plan has no such item")
            continue
        heard = set(plan.heard(ballot.item_index))
        for hotkey, by_aspect in ballot.scores.items():
            if hotkey not in heard:
                problems.append(f"{where}: {hotkey} was not heard on this item")
            unknown = sorted(set(by_aspect) - aspects)
            if unknown:
                problems.append(f"{where}: {hotkey} is scored on {', '.join(unknown)}")
    return problems


# --- a listener's ballot sheet --------------------------------------------------------


def ballot_template(plan: ListeningPlan, secret: str, listener: str) -> str:
    """The sheet one listener fills in, as CSV: a row per item and label, a column per
    aspect, the scores empty. Items on which nothing can be heard have no rows."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["item_index", "label", *plan.aspects])
    for item in plan.items:
        labels = blind_labels(secret, listener, item.item_index, plan.heard(item.item_index))
        for label in labels:
            writer.writerow([item.item_index, label, *[""] * len(plan.aspects)])
    return out.getvalue()


def read_ballot(plan: ListeningPlan, secret: str, listener: str, sheet: str) -> list[Ballot]:
    """A listener's filled sheet as ballots, the labels turned back into entries with
    the secret. An empty cell is a missing score (the ballot is then partial). Raises
    :class:`ListeningError` for a sheet that is not the plan's: another header, a row
    for an item or a label the listener was not given, a row twice, a score that is not
    a whole number from 1 to 5."""
    rows = list(csv.reader(io.StringIO(sheet)))
    if not rows or [cell.strip() for cell in rows[0]] != ["item_index", "label", *plan.aspects]:
        raise ListeningError(f"{listener}: the sheet's header is not item_index, label and the aspects")
    labels_of = {
        item.item_index: blind_labels(secret, listener, item.item_index, plan.heard(item.item_index))
        for item in plan.items
    }
    scores: dict[int, dict[str, dict[str, int]]] = {}
    for number, row in enumerate(rows[1:], start=2):
        cells = [cell.strip() for cell in row]
        if not any(cells):
            continue
        if len(cells) != 2 + len(plan.aspects):
            raise ListeningError(f"{listener}, row {number}: {len(cells)} cells")
        try:
            item_index = int(cells[0])
        except ValueError as exc:
            raise ListeningError(f"{listener}, row {number}: not an item index") from exc
        hotkey = labels_of.get(item_index, {}).get(cells[1])
        if hotkey is None:
            raise ListeningError(f"{listener}, row {number}: no label {cells[1]!r} on item {cells[0]}")
        by_item = scores.setdefault(item_index, {})
        if hotkey in by_item:
            raise ListeningError(f"{listener}, row {number}: item {item_index} label {cells[1]} twice")
        given: dict[str, int] = {}
        for aspect, cell in zip(plan.aspects, cells[2:], strict=True):
            if not cell:
                continue
            if re.fullmatch(r"[0-9]+", cell) is None or not SCORE_MIN <= int(cell) <= SCORE_MAX:
                raise ListeningError(
                    f"{listener}, row {number}: {aspect} is {cell!r}, not a whole number "
                    f"from {SCORE_MIN} to {SCORE_MAX}"
                )
            given[aspect] = int(cell)
        by_item[hotkey] = given
    return [
        Ballot(listener=listener, item_index=item_index, scores=by_item)
        for item_index, by_item in sorted(scores.items())
        # an item on which the listener wrote nothing at all is not a ballot
        if any(by_item.values())
    ]


# --- the podium -----------------------------------------------------------------------


def ballot_value(
    scores: Mapping[str, Mapping[str, int]],
    *,
    finalists: Sequence[str],
    aspects: Sequence[str],
) -> dict[str, Fraction] | None:
    """One counted ballot as each finalist's value: over the aspects, the mean share of
    the other finalists it beats (a tie counts half). ``scores`` holds the finalists
    heard on the item; a finalist absent from it had no mix there and is beaten by all
    that have one. ``None`` when a score of a heard finalist is missing (the caller says
    who was heard); with fewer than two finalists there is nobody to beat."""
    if len(finalists) < 2:
        return None
    others = len(finalists) - 1
    total = {hotkey: Fraction(0) for hotkey in finalists}
    for aspect in aspects:
        column: dict[str, int] = {}
        for hotkey in finalists:
            by_aspect = scores.get(hotkey)
            if by_aspect is None:
                column[hotkey] = SCORE_MIN - 1  # no mix: under every score a mix can get
            elif aspect not in by_aspect:
                return None
            else:
                column[hotkey] = by_aspect[aspect]
        for hotkey in finalists:
            own = column[hotkey]
            beaten = sum(1 for other in finalists if other != hotkey and column[other] < own)
            tied = sum(1 for other in finalists if other != hotkey and column[other] == own)
            total[hotkey] += Fraction(2 * beaten + tied, 2 * others)
    return {hotkey: value / len(aspects) for hotkey, value in total.items()}


def _median(values: Sequence[Fraction]) -> Fraction:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


class ListenerTally(BaseModel):
    """What became of one listener's ballots."""

    model_config = ConfigDict(frozen=True)

    listener: str
    #: ballots handed in
    ballots: int
    #: scored every finalist heard on every item on every aspect
    complete: bool
    #: the first thing that is missing, when not complete
    missing: str | None


class ItemTally(BaseModel):
    """One item in the round."""

    model_config = ConfigDict(frozen=True)

    item_index: int
    #: finalists with a mix on the item
    heard: int
    #: listeners whose ballot on the item counts (the counting listeners, or none when
    #: nothing can be heard on it)
    ballots_counted: int


class Standing(BaseModel):
    """A finalist's place in the round."""

    model_config = ConfigDict(frozen=True)

    place: int
    hotkey: str
    uid: int
    #: the automatic final score (the floors and the tie-break)
    score: float
    #: the listening score as an exact fraction "n/d"; ``None`` in a void round
    listening_score: str | None
    #: the same for display, to six places
    listening_score_rounded: float | None


class ListeningResult(BaseModel):
    """The podium among the finalists and how it came about."""

    model_config = ConfigDict(frozen=True)

    #: ``votes``: decided by the listeners. ``too_few_listeners``: fewer counting
    #: listeners than the competition requires. ``no_votes``: no votes file.
    #: ``not_needed``: fewer than two finalists. In the last three the automatic order
    #: stands.
    outcome: Literal["votes", "too_few_listeners", "no_votes", "not_needed"]
    standings: tuple[Standing, ...]
    items: tuple[ItemTally, ...]
    #: every listener of the plan
    listeners: tuple[ListenerTally, ...]
    counting_listeners: int

    @property
    def decided_by_listeners(self) -> bool:
        return self.outcome == "votes"


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def listener_tallies(plan: ListeningPlan, votes: ListeningVotes | None) -> tuple[ListenerTally, ...]:
    """Every listener of the plan, and whether they count: a listener counts when their
    ballots score every finalist heard on every item on every aspect. Anything less
    takes the listener out whole."""
    by_listener: dict[str, dict[int, Ballot]] = {}
    for ballot in votes.ballots if votes is not None else ():
        by_listener.setdefault(ballot.listener, {})[ballot.item_index] = ballot
    aspects = set(plan.aspects)
    tallies: list[ListenerTally] = []
    for listener in plan.listeners:
        ballots = by_listener.get(listener, {})
        missing: str | None = None
        for item_index in plan.heard_items():
            ballot = ballots.get(item_index)
            if ballot is None:
                missing = f"no ballot on item {item_index}"
                break
            heard = plan.heard(item_index)
            unscored = [h for h in heard if set(ballot.scores.get(h, {})) != aspects]
            if unscored or set(ballot.scores) != set(heard):
                missing = f"item {item_index}: not every entry is scored on every aspect"
                break
        tallies.append(
            ListenerTally(listener=listener, ballots=len(ballots), complete=missing is None, missing=missing)
        )
    return tuple(tallies)


def podium(
    plan: ListeningPlan,
    votes: ListeningVotes | None,
    *,
    min_listeners: int,
) -> ListeningResult:
    """The order among a plan's finalists (module docstring, step 5).

    ``votes`` is a file :func:`votes_problems` has nothing against (it is checked again
    here and refused otherwise), or ``None`` when none was registered. ``min_listeners``
    is the manifest's; it is never under :data:`MIN_LISTENERS_FLOOR`."""
    if min_listeners < MIN_LISTENERS_FLOOR:
        raise ValueError(f"min_listeners is at least {MIN_LISTENERS_FLOOR}")
    finalists = list(plan.finalists)
    hotkeys = [f.hotkey for f in finalists]

    def automatic(
        outcome: str,
        tallies: Sequence[ListenerTally] = (),
        items: Sequence[ItemTally] = (),
    ) -> ListeningResult:
        return ListeningResult(
            outcome=outcome,
            standings=tuple(
                Standing(place=n, hotkey=f.hotkey, uid=f.uid, score=f.score,
                         listening_score=None, listening_score_rounded=None)
                for n, f in enumerate(finalists, start=1)
            ),  # fmt: skip
            items=tuple(items),
            listeners=tuple(tallies),
            counting_listeners=sum(1 for tally in tallies if tally.complete),
        )

    if len(finalists) < 2:
        return automatic("not_needed")
    if votes is None:
        return automatic("no_votes", listener_tallies(plan, None))
    problems = votes_problems(plan, votes)
    if problems:
        raise ListeningError("the votes cannot be used: " + "; ".join(problems[:6]))

    tallies = listener_tallies(plan, votes)
    counting = [tally.listener for tally in tallies if tally.complete]
    ballot_of = {(b.listener, b.item_index): b for b in votes.ballots}
    item_tallies = tuple(
        ItemTally(
            item_index=item.item_index,
            heard=len(plan.heard(item.item_index)),
            ballots_counted=len(counting) if plan.heard(item.item_index) else 0,
        )
        for item in plan.items
    )
    if len(counting) < min_listeners:
        return automatic(
            "too_few_listeners",
            tallies,
            [tally.model_copy(update={"ballots_counted": 0}) for tally in item_tallies],
        )

    item_values: list[dict[str, Fraction]] = []
    for item in plan.items:
        if not plan.heard(item.item_index):
            # nothing to hear: every finalist ties here, which moves nobody
            item_values.append({hotkey: Fraction(1, 2) for hotkey in hotkeys})
            continue
        values = []
        for listener in counting:
            value = ballot_value(
                ballot_of[(listener, item.item_index)].scores, finalists=hotkeys, aspects=plan.aspects
            )
            if value is None:  # a counting listener's ballot is complete by definition
                raise ListeningError(f"{listener}, item {item.item_index}: the ballot is not complete")
            values.append(value)
        item_values.append({hotkey: _median([value[hotkey] for value in values]) for hotkey in hotkeys})

    listening = {
        hotkey: sum((values[hotkey] for values in item_values), Fraction(0)) / len(item_values)
        for hotkey in hotkeys
    }
    ordered = sorted(finalists, key=lambda f: (-listening[f.hotkey], -f.score, f.hotkey, f.uid))
    return ListeningResult(
        outcome="votes",
        standings=tuple(
            Standing(
                place=n, hotkey=f.hotkey, uid=f.uid, score=f.score,
                listening_score=_fraction_text(listening[f.hotkey]),
                listening_score_rounded=round(float(listening[f.hotkey]), 6),
            )
            for n, f in enumerate(ordered, start=1)
        ),  # fmt: skip
        items=item_tallies,
        listeners=tallies,
        counting_listeners=len(counting),
    )


def plan_identity_problems(plan: ListeningPlan, coldkeys: Mapping[str, str]) -> list[str]:
    """Where a plan's candidates name another coldkey than the one ``coldkeys`` (hotkey:
    coldkey, for example the close-block census) gives the same hotkey. A hotkey belongs
    to one coldkey for good, so a difference means the plan's identities are not the
    chain's. A candidate the plan lists as unregistered, and a hotkey the mapping does
    not know, are not compared."""
    return [
        f"candidate {c.hotkey!r} has coldkey {c.coldkey!r} in the plan and {coldkeys[c.hotkey]!r}"
        for c in plan.candidates
        if c.coldkey is not None and c.hotkey in coldkeys and coldkeys[c.hotkey] != c.coldkey
    ]


def listening_places(
    plan: ListeningPlan,
    votes: ListeningVotes | None,
    *,
    min_listeners: int,
    present: Collection[str],
) -> tuple[ListeningResult, dict[str, int]]:
    """The round's outcome and the place it gives each finalist that is still in the
    result (``present``: the hotkeys that are), 1 first.

    Places exist only when the listeners decided the round. A void round, a round with
    no votes and one that was not needed place nobody: the result's order is then the
    automatic order, exactly as on a track without a listening round."""
    result = podium(plan, votes, min_listeners=min_listeners)
    if not result.decided_by_listeners:
        return result, {}
    order = placing(result, present)
    return result, {hotkey: place for place, hotkey in enumerate(order, start=1)}


def placing(result: ListeningResult, present: Collection[str] | None = None) -> tuple[str, ...]:
    """The finalists' hotkeys in podium order, without those that are no longer in the
    competition's result (``present``: the hotkeys that are; ``None``: all). A finalist
    that is gone is skipped, the others keep their order, and nobody takes its seat in
    the round: whoever was not a finalist stays ranked below, by the automatic score."""
    return tuple(
        standing.hotkey
        for standing in result.standings
        if present is None or standing.hotkey in present
    )
