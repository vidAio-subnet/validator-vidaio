"""The listening round as a rule: finalists, the plan, the votes file and the podium.

Everything here is plain data in, plain data out. The properties of the podium formula
are tried on many random rounds (seeded, so a failure repeats): only the order a listener
gives matters, one listener cannot move an item far, a listener with a gap anywhere is no
listener, no item is ever left out, one miner has one finalist, and a round with too few
listeners leaves the automatic order standing.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from typing import Any

import pytest
from pydantic import ValidationError

from vidaio.competition.listening import (
    LABELS,
    MIN_LISTENERS_FLOOR,
    PLAN_SCHEMA,
    SCORE_MAX,
    SCORE_MIN,
    VOTES_SCHEMA,
    Ballot,
    Finalist,
    ListeningError,
    ListeningPlan,
    ListeningVotes,
    PlanItem,
    PlanMix,
    PlanDraw,
    automatic_order,
    ballot_template,
    ballot_value,
    blind_labels,
    draw_instant,
    draw_items,
    draw_key,
    items_heard,
    label_commitment,
    listener_tallies,
    load_plan,
    load_votes,
    placing,
    plan_problems,
    podium,
    read_ballot,
    select_finalists,
    surviving_entries,
    votes_problems,
)

SECRET = "5e" * 32
ASPECTS = ("voice", "timing")
SEEDS = range(60)
LISTENERS = ("L1", "L2", "L3")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def make_plan(
    scores: dict[str, float],
    *,
    items: int = 3,
    aspects: tuple[str, ...] = ASPECTS,
    unheard: set[tuple[str, int]] = frozenset(),
    listeners: tuple[str, ...] = LISTENERS,
) -> ListeningPlan:
    """A plan for the given finalists (hotkey: automatic score, each its own miner) on
    ``items`` items, with the listeners named; ``unheard`` are (hotkey, item) pairs
    without a mix."""
    finalists = automatic_order(
        Finalist(hotkey=hotkey, uid=n, coldkey=f"ck-{hotkey}", score=score)
        for n, (hotkey, score) in enumerate(sorted(scores.items()))
    )
    mixes = []
    for index in range(items):
        for finalist in finalists:
            if (finalist.hotkey, index) in unheard:
                mixes.append(PlanMix(hotkey=finalist.hotkey, item_index=index, problem="no track"))
            else:
                mixes.append(PlanMix(hotkey=finalist.hotkey, item_index=index,
                                     mix_sha256=_sha(f"mix {finalist.hotkey} {index}"),
                                     record_sha256=_sha(f"record {finalist.hotkey} {index}")))  # fmt: skip
    return ListeningPlan(
        competition_id="comp-listening",
        manifest_sha256="a" * 64,
        aspects=aspects,
        finalists=finalists,
        items=[PlanItem(item_index=i, item_commitment=_sha(f"item {i}"), language="es") for i in range(items)],
        mixes=mixes,
        listeners=sorted(listeners),
        label_commitment=label_commitment(SECRET),
    )


def heard_by(plan: ListeningPlan, sheet: "Sheet") -> ListeningPlan:
    """The plan with everybody who wrote on the sheet among its listeners. (A real plan
    names its listeners before anything is heard; the tests write the sheet first.)"""
    names = sorted(set(plan.listeners) | {listener for listener, _item in sheet})
    return plan.model_copy(update={"listeners": tuple(names)})


Sheet = dict[tuple[str, int], dict[str, dict[str, int]]]  # (listener, item) -> hotkey -> aspect -> score


def make_votes(plan: ListeningPlan, sheet: Sheet, **changes: Any) -> ListeningVotes:
    values: dict[str, Any] = dict(
        competition_id=plan.competition_id,
        plan_sha256=plan.digest(),
        label_secret=SECRET,
        aspects=plan.aspects,
        listeners=sorted({listener for listener, _item in sheet}),
        ballots=[Ballot(listener=listener, item_index=item, scores=scores)
                 for (listener, item), scores in sorted(sheet.items())],
    )  # fmt: skip
    values.update(changes)
    return ListeningVotes(**values)


def random_round(rng: random.Random, *, finalists: int | None = None, listeners: int | None = None,
                 items: int | None = None) -> tuple[ListeningPlan, Sheet]:  # fmt: skip
    """A plan and complete ballots from every listener on every item, all random."""
    count = finalists or rng.randint(2, 6)
    names = tuple(f"L{n}" for n in range(listeners or rng.randint(3, 5)))
    plan = make_plan({f"hk{n}": round(rng.uniform(0.3, 1.0), 3) for n in range(count)},
                     items=items or rng.randint(1, 4), listeners=names)  # fmt: skip
    sheet: Sheet = {}
    for listener in names:
        for item in plan.items:
            sheet[(listener, item.item_index)] = {
                f.hotkey: {aspect: rng.randint(SCORE_MIN, SCORE_MAX) for aspect in plan.aspects}
                for f in plan.finalists
            }
    return plan, sheet


def scores_of(plan: ListeningPlan, sheet: Sheet, *, min_listeners: int = 3):
    plan = heard_by(plan, sheet)
    result = podium(plan, make_votes(plan, sheet), min_listeners=min_listeners)
    return result, {s.hotkey: (None if s.listening_score is None else Fraction(s.listening_score))
                    for s in result.standings}  # fmt: skip


# --- finalists ------------------------------------------------------------------------


def test_finalists_are_the_top_entries_that_clear_the_floor_in_the_results_own_order():
    entries = [
        {"hotkey": "hk-c", "uid": 3, "coldkey": "ck-c", "score": 0.62},
        {"hotkey": "hk-a", "uid": 9, "coldkey": "ck-a", "score": 0.80},
        {"hotkey": "hk-b", "uid": 1, "coldkey": "ck-b", "score": 0.80},  # the same score: hotkey decides
        {"hotkey": "hk-d", "uid": 4, "coldkey": "ck-d", "score": 0.30},  # at the floor: in
        {"hotkey": "hk-e", "uid": 5, "coldkey": "ck-e", "score": 0.2999},  # under it: out, whatever the seats
        {"hotkey": "hk-f", "uid": 6, "coldkey": "ck-f", "score": 0.0},
    ]
    chosen = select_finalists(entries, count=3, podium_min_score=0.3)
    assert [f.hotkey for f in chosen] == ["hk-a", "hk-b", "hk-c"]
    assert [f.hotkey for f in select_finalists(entries, count=10, podium_min_score=0.3)] == [
        "hk-a", "hk-b", "hk-c", "hk-d"
    ]  # fmt: skip
    # no floor anchored: the seats alone decide
    assert len(select_finalists(entries, count=10, podium_min_score=None)) == 6
    assert select_finalists(entries, count=2, podium_min_score=0.9) == ()
    assert automatic_order(chosen) == chosen
    for bad in ([entries[0], entries[0]], [entries[0], {**entries[1], "uid": 3}]):
        with pytest.raises(ValueError, match="unique"):
            select_finalists(bad, count=2, podium_min_score=None)
    with pytest.raises(ValueError):
        select_finalists(entries, count=0, podium_min_score=None)
    with pytest.raises(ValidationError):
        select_finalists([{"hotkey": "x", "uid": 1, "coldkey": "c", "score": 1.5}], count=1,
                         podium_min_score=None)  # fmt: skip
    # an entry is somebody's: without the miner it belongs to it cannot be placed
    with pytest.raises(ValidationError):
        select_finalists([{"hotkey": "x", "uid": 1, "score": 0.5}], count=1, podium_min_score=None)


def test_one_miner_has_one_finalist_the_one_the_result_keeps():
    # one miner behind three hotkeys holds the three best scores
    entries = [
        {"hotkey": "hk-a1", "uid": 3, "coldkey": "ck-a", "score": 0.90},
        {"hotkey": "hk-a2", "uid": 1, "coldkey": "ck-a", "score": 0.80},
        {"hotkey": "hk-a3", "uid": 2, "coldkey": "ck-a", "score": 0.88},
        {"hotkey": "hk-b", "uid": 4, "coldkey": "ck-b", "score": 0.70},
        {"hotkey": "hk-c", "uid": 5, "coldkey": "ck-c", "score": 0.60},
        {"hotkey": "hk-d", "uid": 6, "coldkey": "ck-d", "score": 0.50},
    ]
    chosen = select_finalists(entries, count=3, podium_min_score=0.3)
    # the result keeps a miner's lowest uid (its deduplication): that entry is heard,
    # not the miner's best, and the two other seats go to other miners
    assert [f.hotkey for f in chosen] == ["hk-a2", "hk-b", "hk-c"]
    # a plan cannot carry two entries of one miner either
    doc = json.loads(make_plan({"hk-a1": 0.9, "hk-a2": 0.89}).canonical_bytes())
    doc["finalists"] = [{**finalist, "coldkey": "ck-a"} for finalist in doc["finalists"]]
    with pytest.raises(ValidationError, match="one finalist per coldkey"):
        ListeningPlan.model_validate(doc)


def test_a_seat_goes_only_to_an_entry_the_result_will_hold():
    # a miner re-enters under a new hotkey (a higher uid) with a better entry; the result
    # keeps its first one (below the floor), so the seat goes to the next miner instead
    entries = [
        {"hotkey": "hk-old", "uid": 1, "coldkey": "ck-m", "score": 0.20},
        {"hotkey": "hk-new", "uid": 9, "coldkey": "ck-m", "score": 0.95},
        {"hotkey": "hk-b", "uid": 3, "coldkey": "ck-b", "score": 0.90},
        {"hotkey": "hk-c", "uid": 4, "coldkey": "ck-c", "score": 0.85},
        {"hotkey": "hk-d", "uid": 5, "coldkey": "ck-d", "score": 0.80},
    ]
    assert [f.hotkey for f in select_finalists(entries, count=3, podium_min_score=0.3)] == ["hk-b", "hk-c", "hk-d"]
    # the same for one repository account, one source tree, one output under other coldkeys
    for shared in ({"repo_account": "github.com/m"}, {"tree_sha": "ab" * 20}, {"output_digests": ["1" * 64]}):
        twins = [
            {"hotkey": "hk-x1", "uid": 1, "coldkey": "ck-1", "score": 0.40, **shared},
            {"hotkey": "hk-x2", "uid": 2, "coldkey": "ck-2", "score": 0.99, **shared},
            {"hotkey": "hk-b", "uid": 3, "coldkey": "ck-b", "score": 0.90},
        ]
        assert [f.hotkey for f in select_finalists(twins, count=2, podium_min_score=0.3)] == ["hk-b", "hk-x1"]
    # an entry that was not registered when the plan was made holds no seat and keeps no slot
    unregistered = [
        {"hotkey": "hk-u", "uid": None, "coldkey": None, "score": 1.0},
        {"hotkey": "hk-b", "uid": 3, "coldkey": "ck-b", "score": 0.90},
    ]
    assert [f.hotkey for f in select_finalists(unregistered, count=2, podium_min_score=0.3)] == ["hk-b"]
    assert surviving_entries([Finalist(**e) for e in unregistered]) == {"hk-b"}


@pytest.mark.parametrize("seed", SEEDS)
def test_the_finalists_are_the_best_of_the_entries_the_result_keeps(seed):
    rng = random.Random(seed)
    miners = [f"ck{n}" for n in range(rng.randint(1, 6))]
    entries = [
        {"hotkey": f"hk{n}", "uid": n, "coldkey": rng.choice(miners), "score": round(rng.uniform(0, 1), 2)}
        for n in rng.sample(range(40), rng.randint(1, 14))
    ]
    seats, floor = rng.randint(1, 6), rng.choice([None, 0.3, 0.6])
    chosen = select_finalists(entries, count=seats, podium_min_score=floor)
    assert len({f.coldkey for f in chosen}) == len(chosen) <= seats
    assert automatic_order(chosen) == chosen
    # the result's deduplication keeps each miner's lowest uid; of those, the best clear the floor
    kept: dict[str, dict] = {}
    for entry in sorted(entries, key=lambda e: e["uid"]):
        kept.setdefault(entry["coldkey"], entry)
    cleared = [e for e in kept.values() if floor is None or e["score"] >= floor]
    expected = sorted(cleared, key=lambda e: (-e["score"], e["hotkey"], e["uid"]))[:seats]
    assert [f.hotkey for f in chosen] == [e["hotkey"] for e in expected]
    # entries the result drops change nothing: with them taken away the round is the same
    assert select_finalists(list(kept.values()), count=seats, podium_min_score=floor) == chosen


# --- blind labels ---------------------------------------------------------------------


def test_every_listener_and_item_has_its_own_shuffle_which_the_secret_alone_gives():
    hotkeys = [f"hk{n}" for n in range(5)]
    first = blind_labels(SECRET, "L1", 0, hotkeys)
    assert sorted(first) == list("ABCDE") and sorted(first.values()) == hotkeys
    assert blind_labels(SECRET, "L1", 0, reversed(hotkeys)) == first  # the order given means nothing
    # across listeners and items the letters do not line up: over a few of each, every
    # entry is heard under more than one letter
    seen: dict[str, set[str]] = {hotkey: set() for hotkey in hotkeys}
    for listener in ("L1", "L2", "L3"):
        for item in range(4):
            for label, hotkey in blind_labels(SECRET, listener, item, hotkeys).items():
                seen[hotkey].add(label)
    assert all(len(labels) > 1 for labels in seen.values())
    # another secret, another shuffle; and the commitment says nothing of the secret
    assert any(blind_labels("7f" * 32, "L1", item, hotkeys) != blind_labels(SECRET, "L1", item, hotkeys)
               for item in range(4))  # fmt: skip
    assert label_commitment(SECRET) == hashlib.sha256(bytes.fromhex(SECRET)).hexdigest() != SECRET
    for bad in ("5e" * 31, "ZZ" * 32, ""):
        with pytest.raises(ValueError):
            label_commitment(bad)
    with pytest.raises(ValueError, match="pseudonym"):
        blind_labels(SECRET, "Jo Doe", 0, hotkeys)
    with pytest.raises(ValueError, match="at most 26"):
        blind_labels(SECRET, "L1", 0, [f"hk{n}" for n in range(27)])
    assert len(LABELS) == 26


# --- the plan -------------------------------------------------------------------------


def test_a_plan_is_one_canonical_file_that_names_every_mix():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=2, unheard={("hk-c", 1)})
    data = plan.canonical_bytes()
    assert load_plan(data) == plan and plan.digest() == hashlib.sha256(data).hexdigest()
    doc = json.loads(data)
    assert doc["schema"] == PLAN_SCHEMA and data.endswith(b"\n")
    assert [f["hotkey"] for f in doc["finalists"]] == ["hk-a", "hk-b", "hk-c"]
    assert doc["finalists"][0] == {"hotkey": "hk-a", "uid": 0, "coldkey": "ck-hk-a", "score": 0.9,
                                   "packet_digests": [], "run_seconds": None, "audit_bundle_digests": [],
                                   "output_digests": [], "repo_account": None, "tree_sha": None}  # fmt: skip
    # who listens is part of the plan: named before there is anything to hear
    assert doc["listeners"] == ["L1", "L2", "L3"]
    assert plan.heard_items() == (0, 1)
    assert plan.heard(0) == ("hk-a", "hk-b", "hk-c") and plan.heard(1) == ("hk-a", "hk-b")
    assert doc["mixes"][-1] == {"hotkey": "hk-c", "item_index": 1, "mix_sha256": None,
                                "record_sha256": None, "problem": "no track"}  # fmt: skip
    # any other spelling of the same plan is not the plan
    with pytest.raises(ListeningError, match="canonical form"):
        load_plan(json.dumps(doc, indent=1).encode())
    with pytest.raises(ListeningError, match="not a listening plan"):
        load_plan(b"{}")

    def broken(**changes: Any) -> None:
        with pytest.raises(ValidationError):
            ListeningPlan.model_validate({**doc, **changes})

    broken(finalists=doc["finalists"][::-1])  # not in the automatic order
    broken(mixes=doc["mixes"][:-1])  # a (finalist, item) without a line
    broken(mixes=[{**doc["mixes"][0], "problem": "and a problem too"}, *doc["mixes"][1:]])
    broken(mixes=[{**doc["mixes"][0], "record_sha256": None}, *doc["mixes"][1:]])
    broken(items=doc["items"][::-1])
    broken(aspects=["voice", "voice"])
    broken(label_commitment="nope")
    broken(extra=1)
    broken(listeners=["L2", "L1", "L3"])  # once each, in order
    broken(listeners=["L1", "L1", "L2"])
    broken(listeners=["L1", "Jo Doe", "L3"])  # pseudonyms
    broken(listeners=None)
    same_miner = [{**doc["finalists"][0]}, {**doc["finalists"][1], "coldkey": doc["finalists"][0]["coldkey"]},
                  doc["finalists"][2]]  # fmt: skip
    broken(finalists=same_miner)
    # the candidates, when the plan lists them: in the automatic order, each once, and
    # every finalist among them exactly as listed
    candidates = [*doc["finalists"], {**doc["finalists"][0], "hotkey": "hk-z", "uid": 9, "score": 0.1}]
    ListeningPlan.model_validate({**doc, "candidates": candidates, "census_block": 7})
    broken(candidates=candidates[::-1])
    broken(candidates=candidates[1:])  # a finalist that is no candidate
    broken(candidates=[{**candidates[0], "score": 0.95}, *candidates[1:]])  # listed otherwise
    broken(candidates=[*candidates, candidates[-1]])
    broken(finalists=[{**doc["finalists"][0], "packet_digests": ["x" * 64]}, *doc["finalists"][1:]])
    broken(census_block=-1)
    # other listeners, another plan: nobody is added once the plan is fixed
    more = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=2, unheard={("hk-c", 1)},
                     listeners=("L1", "L2", "L3", "L4"))  # fmt: skip
    assert more.digest() != plan.digest()


def test_a_plan_is_held_against_the_manifest_it_claims():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8}, items=2)
    fits = dict(
        competition_id=plan.competition_id, manifest_sha256=plan.manifest_sha256, aspects=ASPECTS,
        finalist_seats=3, min_listeners=3, item_commitments=[_sha("item 0"), _sha("item 1")],
        languages=["es", "es"],
    )  # fmt: skip
    assert plan_problems(plan, **fits) == []
    assert plan_problems(plan, **fits, finalists=plan.finalists) == []
    assert plan_problems(plan, **{**fits, "competition_id": "other"}) == ["the plan is of another competition"]
    assert plan_problems(plan, **{**fits, "manifest_sha256": "b" * 64}) == ["the plan is of another manifest"]
    assert plan_problems(plan, **{**fits, "aspects": ("voice",)}) == ["the plan's aspects are not the manifest's"]
    assert plan_problems(plan, **{**fits, "finalist_seats": 1}) == [
        "the plan has 2 finalists, the manifest allows 1"
    ]
    assert plan_problems(plan, **{**fits, "min_listeners": 4}) == [
        "the plan names 3 listeners, the manifest needs at least 4"
    ]
    # every item is heard: a plan that leaves one out, or has another item, does not fit
    longer = {**fits, "item_commitments": [*fits["item_commitments"], _sha("item 2")], "languages": ["es"] * 3}
    assert plan_problems(plan, **longer) == ["the plan's items are not every item of the manifest, in order"]
    assert plan_problems(plan, **{**fits, "languages": ["es", "fr"]}) == [
        "the plan's items are not every item of the manifest, in order"
    ]
    assert plan_problems(plan, **fits, finalists=plan.finalists[:1]) == [
        "the plan's finalists are not the ones the automatic scores give"
    ]


# --- the items heard: a draw per language -------------------------------------------------

#: 37 clips into Spanish and 37 into Mandarin, as a hidden set might be, and two into French
DRAW_ITEMS = [(n, _sha(f"commitment {n}"), "es" if n < 37 else "zh" if n < 74 else "fr") for n in range(76)]
BLOCK = _sha("block 6012345")
AT = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)


def test_the_draw_is_the_lowest_keys_of_each_language_in_item_order():
    drawn = draw_items(BLOCK, DRAW_ITEMS, 6)
    # stratified: six of each language that has more, all of one that has fewer
    by_language = {language: [i for i in drawn if i[2] == language] for language in ("es", "zh", "fr")}
    assert [len(by_language[x]) for x in ("es", "zh", "fr")] == [6, 6, 2]
    # in item order, and each language's six are its lowest sha256(seed || commitment)
    assert list(drawn) == sorted(drawn)
    for language in ("es", "zh"):
        group = [i for i in DRAW_ITEMS if i[2] == language]
        keys = {i: hashlib.sha256(bytes.fromhex(BLOCK) + bytes.fromhex(i[1])).hexdigest() for i in group}
        assert set(by_language[language]) == set(sorted(group, key=keys.get)[:6])
        assert all(draw_key(BLOCK, i[1]) == keys[i] for i in group)
    # the same seed and items give the same draw, whatever order they come in
    shuffled = list(DRAW_ITEMS)
    random.Random(7).shuffle(shuffled)
    assert draw_items(BLOCK, shuffled, 6) == drawn
    # another block gives another draw
    assert draw_items(_sha("block 6012346"), DRAW_ITEMS, 6) != drawn


def test_a_language_with_no_more_items_than_the_draw_is_heard_whole():
    few = [(0, _sha("a"), "es"), (1, _sha("b"), "zh"), (2, _sha("c"), "es"), (3, _sha("d"), "zh"),
           (4, _sha("e"), "zh")]  # fmt: skip
    drawn = draw_items(BLOCK, few, 2)
    # two Spanish items: both are heard; two of the three Mandarin ones are drawn
    assert [i for i in drawn if i[2] == "es"] == [few[0], few[2]]
    assert len([i for i in drawn if i[2] == "zh"]) == 2 and list(drawn) == sorted(drawn)
    assert draw_items(BLOCK, few, 3) == tuple(few)  # no language has more than three
    assert draw_items(BLOCK, few, 50) == tuple(few)


def test_without_a_draw_every_item_is_heard():
    assert draw_items(BLOCK, DRAW_ITEMS, None) == tuple(DRAW_ITEMS)
    assert items_heard(DRAW_ITEMS, None) == tuple(DRAW_ITEMS)
    draw = PlanDraw(items_per_language=4, at=AT, block=6012345, block_hash=BLOCK)
    assert items_heard(DRAW_ITEMS, draw) == draw_items(BLOCK, DRAW_ITEMS, 4)
    with pytest.raises(ValueError, match="block hash"):
        draw_items("not a hash", DRAW_ITEMS, 4)
    with pytest.raises(ValueError, match="once each"):
        draw_items(BLOCK, [*DRAW_ITEMS, DRAW_ITEMS[0]], 4)


def test_the_draws_instant_is_the_end_time_less_the_window():
    end = datetime(2026, 12, 21, 13, 30, tzinfo=timezone(timedelta(hours=2)))
    assert draw_instant(end, 24) == datetime(2026, 12, 20, 11, 30, tzinfo=timezone.utc)
    assert draw_instant(end, 1.5).tzinfo == timezone.utc
    with pytest.raises(ValueError, match="timezone"):
        draw_instant(datetime(2026, 12, 21), 24)


def drawn_plan(items: list[tuple[int, str, str]], per_language: int, *, block_hash: str = BLOCK,
               finalists: tuple[str, ...] = ("hk-a", "hk-b")) -> ListeningPlan:  # fmt: skip
    draw = PlanDraw(items_per_language=per_language, at=AT, block=6012345, block_hash=block_hash)
    heard = items_heard(items, draw)
    order = automatic_order(Finalist(hotkey=h, uid=n, coldkey=f"ck-{h}", score=0.9 - n / 10)
                            for n, h in enumerate(finalists))  # fmt: skip
    return ListeningPlan(
        competition_id="comp-listening", manifest_sha256="a" * 64, aspects=ASPECTS, finalists=order,
        items=[PlanItem(item_index=i, item_commitment=c, language=lang) for i, c, lang in heard], draw=draw,
        mixes=[PlanMix(hotkey=f.hotkey, item_index=i, mix_sha256=_sha(f"m{f.hotkey}{i}"),
                       record_sha256=_sha(f"r{f.hotkey}{i}")) for i, _c, _l in heard for f in order],
        listeners=LISTENERS, label_commitment=label_commitment(SECRET),
    )  # fmt: skip


def test_a_drawn_plan_records_its_draw_and_a_plan_without_one_keeps_its_bytes():
    plan = drawn_plan(DRAW_ITEMS, 6)
    data = plan.canonical_bytes()
    assert load_plan(data) == plan
    doc = json.loads(data)
    assert doc["draw"] == {"items_per_language": 6, "at": "2026-12-20T12:00:00Z", "block": 6012345,
                           "block_hash": BLOCK}  # fmt: skip
    assert [i["item_index"] for i in doc["items"]] == [i for i, _c, _l in draw_items(BLOCK, DRAW_ITEMS, 6)]
    # a plan that hears every item has no draw key at all: its bytes are what they were
    plain = make_plan({"hk-a": 0.9, "hk-b": 0.8}, items=2)
    assert "draw" not in json.loads(plain.canonical_bytes())
    with pytest.raises(ListeningError, match="canonical form"):
        load_plan(_canonical_with(plain, draw=None))
    # a drawn plan never hears more of a language than its draw takes
    with pytest.raises(ValidationError, match="at most items_per_language"):
        ListeningPlan.model_validate({**doc, "draw": {**doc["draw"], "items_per_language": 5}})
    with pytest.raises(ValidationError):
        ListeningPlan.model_validate({**doc, "draw": {**doc["draw"], "block_hash": "nope"}})


def _canonical_with(plan: ListeningPlan, **extra: Any) -> bytes:
    doc = {**json.loads(plan.canonical_bytes()), **extra}
    return (json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def test_a_drawn_plan_is_held_to_the_draw_its_manifest_states():
    commitments = [c for _i, c, _l in DRAW_ITEMS]
    languages = [lang for _i, _c, lang in DRAW_ITEMS]
    plan = drawn_plan(DRAW_ITEMS, 6)
    fits = dict(
        competition_id=plan.competition_id, manifest_sha256=plan.manifest_sha256, aspects=ASPECTS,
        finalist_seats=3, min_listeners=3, item_commitments=commitments, languages=languages,
        items_per_language=6, draw_at=AT,
    )  # fmt: skip
    assert plan_problems(plan, **fits) == []
    # a plan whose items are not the draw its block gives: one drawn item swapped for
    # another of the same language
    heard = {i.item_index for i in plan.items}
    left_out = next(i for i in DRAW_ITEMS if i[2] == "es" and i[0] not in heard)
    swapped_items = sorted(
        [(i.item_index, i.item_commitment, i.language) for i in plan.items if i.item_index != min(heard)]
        + [left_out]
    )
    swapped = plan.model_copy(update={
        "items": tuple(PlanItem(item_index=i, item_commitment=c, language=lang) for i, c, lang in swapped_items),
        "mixes": tuple(PlanMix(hotkey=f.hotkey, item_index=i, mix_sha256=_sha(f"m{f.hotkey}{i}"),
                               record_sha256=_sha(f"r{f.hotkey}{i}"))
                       for i, _c, _l in swapped_items for f in plan.finalists),
    })  # fmt: skip
    assert plan_problems(swapped, **fits) == ["the plan's items are not the manifest's items its draw's block gives"]
    # the same items under another block are not that block's draw
    reblocked = plan.model_copy(update={"draw": plan.draw.model_copy(update={"block_hash": _sha("other")})})
    assert plan_problems(reblocked, **fits) == ["the plan's items are not the manifest's items its draw's block gives"]
    # the draw is the manifest's: as many per language, fixed at its instant
    assert plan_problems(plan, **{**fits, "items_per_language": 7}) == [
        "the plan draws 6 items per language, the manifest 7"
    ]
    assert plan_problems(plan, **{**fits, "draw_at": AT + timedelta(hours=1)}) == [
        "the plan's draw is not fixed at the manifest's instant (end_time less window_hours)"
    ]
    assert plan_problems(plan, **{**fits, "items_per_language": None, "draw_at": None}) == [
        "the plan draws its items and the manifest hears every item"
    ]
    # a plan that hears every item where the manifest draws
    every = make_plan({"hk-a": 0.9, "hk-b": 0.8}, items=2)
    two = {**fits, "item_commitments": [_sha("item 0"), _sha("item 1")], "languages": ["es", "es"]}
    assert plan_problems(every, **two) == ["the manifest draws 6 items per language and the plan does not"]


# --- the votes file -------------------------------------------------------------------


def _full(plan: ListeningPlan, listeners=LISTENERS, score: int = 3) -> Sheet:
    return {(listener, item.item_index): {hotkey: {a: score for a in plan.aspects}
                                         for hotkey in plan.heard(item.item_index)}
            for listener in listeners for item in plan.items}  # fmt: skip


def test_a_votes_file_is_canonical_and_about_one_plan():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8}, items=2)
    votes = make_votes(plan, _full(plan))
    data = votes.canonical_bytes()
    assert load_votes(data) == votes and votes.digest() == hashlib.sha256(data).hexdigest()
    assert json.loads(data)["schema"] == VOTES_SCHEMA
    assert votes_problems(plan, votes) == []
    with pytest.raises(ListeningError, match="canonical form"):
        load_votes(data.replace(b'"schema"', b' "schema"'))
    # scores are whole numbers from 1 to 5, and nothing else
    for bad in (0, 6, 2.5, "4", True, None):
        with pytest.raises(ValidationError):
            Ballot(listener="L1", item_index=0, scores={"hk-a": {"voice": bad}})
    with pytest.raises(ValidationError):
        Ballot(listener="not a pseudonym", item_index=0, scores={})
    # listeners once each, ballots once each
    with pytest.raises(ValidationError):
        make_votes(plan, _full(plan), listeners=["L1", "L1", "L2", "L3"])
    twice = [Ballot(listener="L1", item_index=0, scores={})] * 2
    with pytest.raises(ValidationError):
        make_votes(plan, {}, listeners=["L1"], ballots=twice)


def test_what_a_votes_file_may_not_say():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=2, unheard={("hk-c", 1)})
    sheet = _full(plan)

    def problems(**changes: Any) -> list[str]:
        return votes_problems(plan, make_votes(plan, sheet, **changes))

    assert problems() == []
    assert problems(competition_id="other") == ["the votes are of another competition"]
    assert problems(plan_sha256="c" * 64) == ["the votes are on another plan"]
    assert problems(label_secret="7f" * 32) == ["the label secret does not open the plan's commitment"]
    assert problems(aspects=("voice",)) == ["the votes' aspects are not the plan's"]
    assert problems(listeners=["L1", "L2"])[0] == "L3, item 0: the listener is not in the file's list"
    # only the plan's listeners vote
    stranger = {**sheet, ("L9", 0): sheet[("L1", 0)]}
    assert votes_problems(plan, make_votes(plan, stranger)) == ["not listeners of the plan: L9"]
    bad = {**sheet, ("L1", 7): {"hk-a": {"voice": 3, "timing": 3}}}
    assert votes_problems(plan, make_votes(plan, bad)) == ["L1, item 7: the plan has no such item"]
    # an entry that was not heard on the item, an entry that is no finalist, an aspect
    # nobody was asked about
    bad = {**sheet, ("L1", 1): {**sheet[("L1", 1)], "hk-c": {"voice": 5, "timing": 5}}}
    assert votes_problems(plan, make_votes(plan, bad)) == ["L1, item 1: hk-c was not heard on this item"]
    bad = {**sheet, ("L2", 0): {**sheet[("L2", 0)], "hk-z": {"voice": 5, "timing": 5}}}
    assert votes_problems(plan, make_votes(plan, bad)) == ["L2, item 0: hk-z was not heard on this item"]
    bad = {**sheet, ("L2", 0): {**sheet[("L2", 0)], "hk-a": {"voice": 5, "timing": 5, "charm": 5}}}
    assert votes_problems(plan, make_votes(plan, bad)) == ["L2, item 0: hk-a is scored on charm"]
    # a ballot with gaps and a listener who handed nothing in are not file problems: the
    # podium deals with them (such a listener does not count)
    partial = {**sheet, ("L1", 0): {"hk-a": {"voice": 3}}}
    assert votes_problems(plan, make_votes(plan, partial)) == []
    absent = {key: value for key, value in sheet.items() if key[0] != "L3"}
    assert votes_problems(plan, make_votes(plan, absent)) == []
    # the podium refuses a file with problems instead of computing on it
    with pytest.raises(ListeningError, match="another plan"):
        podium(plan, make_votes(plan, sheet, plan_sha256="c" * 64), min_listeners=3)


# --- a listener's sheet ---------------------------------------------------------------


def test_a_listeners_sheet_is_blind_and_reads_back_as_ballots():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=2, unheard={("hk-c", 1)})
    sheet = ballot_template(plan, SECRET, "L1")
    rows = [row.split(",") for row in sheet.splitlines()]
    assert rows[0] == ["item_index", "label", "voice", "timing"]
    # item 0 has three entries to hear, item 1 two; no hotkey anywhere
    assert [(row[0], row[1]) for row in rows[1:]] == [
        ("0", "A"), ("0", "B"), ("0", "C"), ("1", "A"), ("1", "B")
    ]  # fmt: skip
    assert "hk-" not in sheet and all(row[2:] == ["", ""] for row in rows[1:])
    # the listener fills it in: on each item, A is best
    filled = "\n".join(
        [",".join(rows[0])] + [f"{item},{label},{5 - ord(label) + ord('A')},{4}" for item, label, *_ in rows[1:]]
    )
    ballots = read_ballot(plan, SECRET, "L1", filled)
    assert [(b.listener, b.item_index) for b in ballots] == [("L1", 0), ("L1", 1)]
    for ballot in ballots:
        labels = blind_labels(SECRET, "L1", ballot.item_index, plan.heard(ballot.item_index))
        assert ballot.scores[labels["A"]] == {"voice": 5, "timing": 4}
        assert ballot.scores[labels["B"]] == {"voice": 4, "timing": 4}
        assert set(ballot.scores) == set(labels.values())
    # another listener's sheet read with this listener's name would be un-blinded wrongly:
    # the labels are the listener's own
    assert ballot_template(plan, SECRET, "L2") == sheet  # same shape...
    assert any(blind_labels(SECRET, "L2", i, plan.heard(i)) != blind_labels(SECRET, "L1", i, plan.heard(i))
               for i in range(2))  # ...another shuffle
    # empty cells are missing scores (a partial ballot); an untouched item is no ballot
    half = "item_index,label,voice,timing\n0,A,5,\n0,B,4,4\n0,C,3,3\n1,A,,\n1,B,,\n"
    ballots = read_ballot(plan, SECRET, "L1", half)
    assert [b.item_index for b in ballots] == [0]
    labels = blind_labels(SECRET, "L1", 0, plan.heard(0))
    assert ballots[0].scores[labels["A"]] == {"voice": 5}


@pytest.mark.parametrize(
    ("sheet", "message"),
    [
        ("item,label,voice,timing\n", "header"),
        ("item_index,label,voice,timing\n0,Z,3,3\n", "no label 'Z' on item 0"),
        ("item_index,label,voice,timing\n9,A,3,3\n", "no label 'A' on item 9"),
        ("item_index,label,voice,timing\n0,A,3,3\n0,A,4,4\n", "twice"),
        ("item_index,label,voice,timing\n0,A,6,3\n", "not a whole number from 1 to 5"),
        ("item_index,label,voice,timing\n0,A,3.5,3\n", "not a whole number from 1 to 5"),
        ("item_index,label,voice,timing\n0,A,good,3\n", "not a whole number from 1 to 5"),
        ("item_index,label,voice,timing\nx,A,3,3\n", "not an item index"),
        ("item_index,label,voice,timing\n0,A,3\n", "3 cells"),
        ("", "header"),
    ],
)
def test_a_sheet_that_is_not_the_plans_is_refused(sheet, message):
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=2)
    with pytest.raises(ListeningError, match=message):
        read_ballot(plan, SECRET, "L1", sheet)


# --- the podium: worked by hand -------------------------------------------------------


def test_the_podium_by_hand():
    # three finalists, one item, two aspects, three listeners
    plan = make_plan({"hk-a": 0.90, "hk-b": 0.80, "hk-c": 0.70}, items=1)

    def ballot(a, b, c):
        return {"hk-a": dict(zip(ASPECTS, a)), "hk-b": dict(zip(ASPECTS, b)), "hk-c": dict(zip(ASPECTS, c))}

    sheet = {
        # L1: c clearly best on both; a over b on voice, tied on timing
        ("L1", 0): ballot((3, 2), (2, 2), (5, 4)),
        # L2: the same order, on another part of the scale
        ("L2", 0): ballot((2, 1), (1, 1), (3, 2)),
        # L3: disagrees entirely: a best, c worst
        ("L3", 0): ballot((5, 5), (3, 3), (1, 1)),
    }
    # L1 and L2, per aspect, shares of the two others beaten (a tie is half):
    #   voice  a 1/2, b 0, c 1     timing  a 1/4, b 1/4, c 1     -> a 3/8, b 1/8, c 1
    assert ballot_value(sheet[("L1", 0)], finalists=["hk-a", "hk-b", "hk-c"], aspects=ASPECTS) == {
        "hk-a": Fraction(3, 8), "hk-b": Fraction(1, 8), "hk-c": Fraction(1)
    }  # fmt: skip
    assert ballot_value(sheet[("L2", 0)], finalists=["hk-a", "hk-b", "hk-c"], aspects=ASPECTS) == ballot_value(
        sheet[("L1", 0)], finalists=["hk-a", "hk-b", "hk-c"], aspects=ASPECTS
    )
    # L3: a 1, b 1/2, c 0. The medians over the three listeners: a 3/8, b 1/8, c 1
    result, listening = scores_of(plan, sheet)
    assert result.outcome == "votes" and result.decided_by_listeners
    assert listening == {"hk-c": Fraction(1), "hk-a": Fraction(3, 8), "hk-b": Fraction(1, 8)}
    assert [(s.place, s.hotkey) for s in result.standings] == [(1, "hk-c"), (2, "hk-a"), (3, "hk-b")]
    assert result.standings[0].listening_score == "1/1" and result.standings[0].listening_score_rounded == 1.0
    assert result.standings[1].listening_score == "3/8" and result.standings[1].score == 0.90
    assert [t.model_dump() for t in result.items] == [{"item_index": 0, "heard": 3, "ballots_counted": 3}]
    assert result.counting_listeners == 3
    assert [t.model_dump() for t in result.listeners] == [
        {"listener": name, "ballots": 1, "complete": True, "missing": None} for name in LISTENERS
    ]
    # the listeners turned the automatic order (a, b, c) around; with an even number of
    # listeners the median is the mean of the two in the middle
    four = {**sheet, ("L4", 0): ballot((5, 5), (3, 3), (1, 1))}
    _result, listening = scores_of(plan, four)
    assert listening["hk-a"] == (Fraction(3, 8) + Fraction(1)) / 2
    assert listening["hk-c"] == Fraction(1, 2)


def test_ties_go_to_the_automatic_score_and_then_to_the_order_of_today():
    plan = make_plan({"hk-b": 0.80, "hk-a": 0.80, "hk-c": 0.95}, items=2)
    result, listening = scores_of(plan, _full(plan))  # everybody scores everything the same
    assert set(listening.values()) == {Fraction(1, 2)}
    # all tied in the listening: the higher automatic score first, then the hotkey
    assert [s.hotkey for s in result.standings] == ["hk-c", "hk-a", "hk-b"]
    assert result.outcome == "votes"  # a tie is a result of the round, not a void round


def test_an_entry_without_a_mix_on_an_item_is_beaten_there_by_all_that_have_one():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7, "hk-d": 0.6}, items=1,
                     unheard={("hk-a", 0), ("hk-b", 0)})  # fmt: skip
    sheet = {(listener, 0): {"hk-c": {"voice": 1, "timing": 1}, "hk-d": {"voice": 2, "timing": 1}}
             for listener in ("L1", "L2", "L3")}  # fmt: skip
    result, listening = scores_of(plan, sheet)
    # d beats c on voice and ties on timing; both beat the two with nothing to hear,
    # which tie with each other (and the tie goes to the automatic score)
    assert listening == {"hk-d": Fraction(11, 12), "hk-c": Fraction(3, 4), "hk-a": Fraction(1, 6),
                         "hk-b": Fraction(1, 6)}  # fmt: skip
    assert [s.hotkey for s in result.standings] == ["hk-d", "hk-c", "hk-a", "hk-b"]
    assert result.items[0].heard == 2
    # an item on which nobody can be heard has nothing to score: the finalists tie
    # there, which moves nobody, and a listener is complete without a ballot on it
    silent = make_plan({"hk-a": 0.9, "hk-b": 0.8}, items=2, unheard={("hk-a", 1), ("hk-b", 1)})
    assert silent.heard_items() == (0,)
    sheet = {(listener, 0): {"hk-a": {"voice": 2, "timing": 2}, "hk-b": {"voice": 4, "timing": 4}}
             for listener in ("L1", "L2", "L3")}  # fmt: skip
    result, listening = scores_of(silent, sheet)
    assert [(t.item_index, t.heard, t.ballots_counted) for t in result.items] == [(0, 2, 3), (1, 0, 0)]
    assert listening == {"hk-b": Fraction(3, 4), "hk-a": Fraction(1, 4)}
    assert [s.hotkey for s in result.standings] == ["hk-b", "hk-a"] and result.counting_listeners == 3


# --- the podium: void rounds ----------------------------------------------------------


def test_a_round_with_too_few_listeners_leaves_the_automatic_order_standing():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=3)
    automatic = ["hk-a", "hk-b", "hk-c"]
    reverse = {"hk-a": {"voice": 1, "timing": 1}, "hk-b": {"voice": 3, "timing": 3}, "hk-c": {"voice": 5, "timing": 5}}
    full = {(listener, item): reverse for listener in LISTENERS for item in range(3)}
    assert [s.hotkey for s in scores_of(plan, full)[0].standings] == automatic[::-1]

    # no votes file at all
    result = podium(plan, None, min_listeners=3)
    assert result.outcome == "no_votes" and not result.decided_by_listeners
    assert [s.hotkey for s in result.standings] == automatic
    assert all(s.listening_score is None and s.listening_score_rounded is None for s in result.standings)
    assert result.items == () and result.counting_listeners == 0
    assert [(t.listener, t.complete) for t in result.listeners] == [(name, False) for name in LISTENERS]

    # two listeners where three are needed
    two = {key: value for key, value in full.items() if key[0] != "L3"}
    result, _ = scores_of(plan, two)
    assert result.outcome == "too_few_listeners" and [s.hotkey for s in result.standings] == automatic
    assert result.counting_listeners == 2
    assert [(t.listener, t.complete, t.missing) for t in result.listeners] == [
        ("L1", True, None), ("L2", True, None), ("L3", False, "no ballot on item 0"),
    ]  # fmt: skip
    assert all(s.listening_score is None for s in result.standings)

    # the third listener left ONE item out. Items 0 and 1 have three ballots each, and
    # still nothing counts: a listener is in for every item or for none, and no item is
    # decided by fewer listeners than the round needs
    gap = {key: value for key, value in full.items() if key != ("L3", 2)}
    result, _ = scores_of(plan, gap)
    assert result.outcome == "too_few_listeners" and [s.hotkey for s in result.standings] == automatic
    assert result.listeners[2].model_dump() == {
        "listener": "L3", "ballots": 2, "complete": False, "missing": "no ballot on item 2",
    }  # fmt: skip
    # ...and one cell left empty on one item does the same
    cell = {**full, ("L3", 1): {**reverse, "hk-b": {"voice": 3}}}
    result, _ = scores_of(plan, cell)
    assert result.outcome == "too_few_listeners"
    assert result.listeners[2].missing == "item 1: not every entry is scored on every aspect"

    # a round is never decided by fewer than three listeners, whatever is asked for
    assert MIN_LISTENERS_FLOOR == 3
    for low in (0, 1, 2):
        with pytest.raises(ValueError, match="at least 3"):
            podium(heard_by(plan, two), make_votes(heard_by(plan, two), two), min_listeners=low)
    # a competition can ask for more
    assert scores_of(plan, full, min_listeners=4)[0].outcome == "too_few_listeners"

    # fewer than two finalists: nothing to decide
    for scores in ({"hk-a": 0.9}, {}):
        alone = make_plan(scores, items=1)
        result = podium(alone, None, min_listeners=3)
        assert result.outcome == "not_needed" and [s.hotkey for s in result.standings] == list(scores)


def test_a_listener_who_did_not_finish_is_out_and_the_others_decide():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=2, listeners=("L1", "L2", "L3", "L4"))
    up = {"hk-a": {"voice": 5, "timing": 5}, "hk-b": {"voice": 3, "timing": 3}, "hk-c": {"voice": 1, "timing": 1}}
    down = {"hk-a": {"voice": 1, "timing": 1}, "hk-b": {"voice": 3, "timing": 3}, "hk-c": {"voice": 5, "timing": 5}}
    three = {(listener, item): up for listener in LISTENERS for item in range(2)}
    # L4 scores item 0 against everybody else and never gets to item 1
    result, listening = scores_of(plan, {**three, ("L4", 0): down})
    assert result.outcome == "votes" and result.counting_listeners == 3
    assert [(t.listener, t.complete) for t in result.listeners] == [
        ("L1", True), ("L2", True), ("L3", True), ("L4", False)
    ]  # fmt: skip
    # what L4 wrote on item 0 counts for nothing: the result is the three others' alone
    assert (result.standings, listening) == (scores_of(plan, three)[0].standings, scores_of(plan, three)[1])
    assert [t.ballots_counted for t in result.items] == [3, 3]
    # tallies can be read without computing a podium
    votes = make_votes(plan, {**three, ("L4", 0): down})
    assert [t.complete for t in listener_tallies(plan, votes)] == [True, True, True, False]


def test_a_finalist_that_is_gone_is_skipped_and_nobody_takes_its_seat():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=1)
    reverse = {"hk-a": {"voice": 1, "timing": 1}, "hk-b": {"voice": 3, "timing": 3}, "hk-c": {"voice": 5, "timing": 5}}
    result, listening = scores_of(plan, {(listener, 0): reverse for listener in ("L1", "L2", "L3")})
    assert placing(result) == ("hk-c", "hk-b", "hk-a")
    # b left the competition after the round: the others keep their order, and their
    # listening scores are the ones the round gave (b was heard, and counted, with them)
    assert placing(result, present={"hk-a", "hk-c", "hk-z"}) == ("hk-c", "hk-a")
    assert listening["hk-c"] == 1 and listening["hk-a"] == 0
    assert placing(result, present=set()) == ()


# --- the podium: properties, on random rounds ------------------------------------------


def _remap_columns(rng: random.Random, plan: ListeningPlan, sheet: Sheet) -> Sheet:
    """Every listener's scores on every item and aspect, moved to other numbers in the
    same order: what a listener who uses the scale differently would have written."""
    out: Sheet = {}
    for key, scores in sheet.items():
        moved = {hotkey: dict(by) for hotkey, by in scores.items()}
        for aspect in plan.aspects:
            used = sorted({by[aspect] for by in scores.values()})
            targets = sorted(rng.sample(range(SCORE_MIN, SCORE_MAX + 1), len(used)))
            mapping = dict(zip(used, targets))
            for hotkey in moved:
                moved[hotkey][aspect] = mapping[scores[hotkey][aspect]]
        out[key] = moved
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_only_the_order_a_listener_gives_matters(seed):
    rng = random.Random(seed)
    plan, sheet = random_round(rng)
    result, listening = scores_of(plan, sheet)
    moved_result, moved = scores_of(plan, _remap_columns(rng, plan, sheet))
    # the same listening scores to the last digit, and the same podium
    assert moved == listening
    assert [s.hotkey for s in moved_result.standings] == [s.hotkey for s in result.standings]


def test_a_harsh_and_a_generous_listener_weigh_the_same():
    plan = make_plan({"hk-a": 0.9, "hk-b": 0.8, "hk-c": 0.7}, items=1)
    order = ["hk-b", "hk-c", "hk-a"]  # best first, for everybody

    def ballots(scale: list[int]) -> dict[str, dict[str, int]]:
        return {hotkey: {aspect: scale[n] for aspect in ASPECTS} for n, hotkey in enumerate(order)}

    generous, harsh, wide = ballots([5, 4, 4]), ballots([2, 1, 1]), ballots([5, 1, 1])
    for mix in ([generous, harsh, wide], [harsh] * 3, [wide, wide, generous]):
        _result, listening = scores_of(plan, {(f"L{n}", 0): b for n, b in enumerate(mix)})
        assert listening == {"hk-b": Fraction(1), "hk-c": Fraction(1, 4), "hk-a": Fraction(1, 4)}


@pytest.mark.parametrize("seed", SEEDS)
def test_one_listener_cannot_move_an_item_past_what_the_others_say(seed):
    rng = random.Random(seed)
    plan, sheet = random_round(rng, items=1)
    hotkeys = [f.hotkey for f in plan.finalists]
    listeners = sorted({listener for listener, _ in sheet})
    values = {listener: ballot_value(sheet[(listener, 0)], finalists=hotkeys, aspects=plan.aspects)
              for listener in listeners}  # fmt: skip
    _result, listening = scores_of(plan, sheet)
    # whatever one listener writes, every entry's value stays between the lowest and the
    # highest of what the OTHER listeners gave it
    for odd in listeners:
        others = [values[listener] for listener in listeners if listener != odd]
        for hotkey in hotkeys:
            low, high = min(v[hotkey] for v in others), max(v[hotkey] for v in others)
            assert low <= listening[hotkey] <= high, (odd, hotkey)
    # so when all the others agree, the one who does not changes nothing at all
    agreed = sheet[(listeners[0], 0)]
    united = {(listener, 0): agreed for listener in listeners[1:]}
    _result, alone = scores_of(plan, {**united, (listeners[0], 0): agreed})
    _result, against = scores_of(plan, {**united, (listeners[0], 0): sheet[(listeners[-1], 0)]})
    assert against == alone


@pytest.mark.parametrize("seed", SEEDS)
def test_a_listener_with_a_gap_anywhere_is_no_listener(seed):
    rng = random.Random(seed)
    plan, sheet = random_round(rng, listeners=5)
    # one listener leaves one cell empty somewhere, leaves an entry out, or skips an item
    key = rng.choice(sorted(sheet))
    hotkey = rng.choice(sorted(sheet[key]))
    partial = {h: dict(by) for h, by in sheet[key].items()}
    how = rng.choice(["cell", "entry", "item"])
    if how == "cell":
        del partial[hotkey][rng.choice(plan.aspects)]
    elif how == "entry":
        del partial[hotkey]
    with_gap = {k: v for k, v in sheet.items() if not (how == "item" and k == key)}
    if how != "item":
        with_gap[key] = partial
    result, listening = scores_of(plan, with_gap)
    # the same as if that listener had handed in nothing at all, on any item
    gone = {k: v for k, v in sheet.items() if k[0] != key[0]}
    without, expected = scores_of(plan, gone)
    assert listening == expected
    assert [s.hotkey for s in result.standings] == [s.hotkey for s in without.standings]
    assert result.counting_listeners == 4
    assert [t.listener for t in result.listeners if not t.complete] == [key[0]]
    assert all(t.ballots_counted == 4 for t in result.items)


@pytest.mark.parametrize("seed", SEEDS)
def test_every_item_counts_with_every_counting_listener(seed):
    rng = random.Random(seed)
    plan, sheet = random_round(rng)
    result, listening = scores_of(plan, sheet)
    hotkeys = [f.hotkey for f in plan.finalists]
    listeners = sorted({listener for listener, _ in sheet})
    # worked out again from the definition: the mean, over ALL the items, of the median
    # over ALL the listeners of what each ballot gives
    expected = {hotkey: Fraction(0) for hotkey in hotkeys}
    for item in plan.items:
        values = [ballot_value(sheet[(listener, item.item_index)], finalists=hotkeys, aspects=plan.aspects)
                  for listener in listeners]  # fmt: skip
        for hotkey in hotkeys:
            ordered = sorted(value[hotkey] for value in values)
            middle = len(ordered) // 2
            median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
            expected[hotkey] += median / len(plan.items)
    assert listening == expected
    assert [(t.item_index, t.ballots_counted) for t in result.items] == [
        (item.item_index, len(listeners)) for item in plan.items
    ]
    # and there is no way to ask for an item to be left out
    with pytest.raises(TypeError):
        podium(plan, make_votes(plan, sheet), min_listeners=3, min_items=1)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_result_does_not_depend_on_names_or_on_the_order_of_the_file(seed):
    rng = random.Random(seed)
    plan, sheet = random_round(rng)
    _result, listening = scores_of(plan, sheet)
    # the listeners under other pseudonyms
    listeners = sorted({listener for listener, _ in sheet})
    renamed = dict(zip(listeners, rng.sample([f"P{n}" for n in range(20)], len(listeners))))
    _result, other = scores_of(plan, {(renamed[listener], item): v for (listener, item), v in sheet.items()})
    assert other == listening
    # every finalist's listening score is a share, between 0 and 1; and inside a ballot
    # the finalists' values add up to half their number (each pair shares one point)
    assert all(0 <= value <= 1 for value in listening.values())
    total = sum(
        sum(ballot_value(v, finalists=[f.hotkey for f in plan.finalists], aspects=plan.aspects).values())
        for v in sheet.values()
    )
    assert total == Fraction(len(plan.finalists), 2) * len(sheet)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_better_score_never_costs_the_entry_and_never_helps_another(seed):
    rng = random.Random(seed)
    plan, sheet = random_round(rng)
    key = rng.choice(sorted(sheet))
    hotkey = rng.choice(sorted(sheet[key]))
    aspect = rng.choice(plan.aspects)
    if sheet[key][hotkey][aspect] == SCORE_MAX:
        return
    raised = {h: dict(by) for h, by in sheet[key].items()}
    raised[hotkey][aspect] += 1
    _result, before = scores_of(plan, sheet)
    _result, after = scores_of(plan, {**sheet, key: raised})
    assert after[hotkey] >= before[hotkey]
    assert all(after[other] <= before[other] for other in before if other != hotkey)


@pytest.mark.parametrize("seed", SEEDS)
def test_whom_every_listener_puts_first_is_first_and_whom_all_put_last_is_last(seed):
    rng = random.Random(seed)
    plan, sheet = random_round(rng)
    hotkeys = [f.hotkey for f in plan.finalists]
    best, worst = rng.sample(hotkeys, 2)
    for scores in sheet.values():
        for aspect in plan.aspects:
            for hotkey in hotkeys:  # everybody else strictly in between
                scores[hotkey][aspect] = rng.randint(SCORE_MIN + 1, SCORE_MAX - 1)
            scores[best][aspect], scores[worst][aspect] = SCORE_MAX, SCORE_MIN
    result, listening = scores_of(plan, sheet)
    assert listening[best] == 1 and listening[worst] == 0
    assert result.standings[0].hotkey == best and result.standings[-1].hotkey == worst
    # whatever the automatic scores said
    assert {s.hotkey for s in result.standings} == set(hotkeys)


@pytest.mark.parametrize("seed", SEEDS)
def test_ties_in_the_listening_follow_the_automatic_order(seed):
    rng = random.Random(seed)
    plan, sheet = random_round(rng)
    result, listening = scores_of(plan, sheet)
    order = [s.hotkey for s in result.standings]
    automatic = {f.hotkey: (-f.score, f.hotkey, f.uid) for f in plan.finalists}
    for first, second in zip(order, order[1:]):
        assert listening[first] >= listening[second]
        if listening[first] == listening[second]:
            assert automatic[first] < automatic[second]
    assert [s.place for s in result.standings] == list(range(1, len(order) + 1))
