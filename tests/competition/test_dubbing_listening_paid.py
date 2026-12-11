"""The listening round on the paid path, as pure functions: the order of a result with
and without listening places, the paid places and the crown on such an order, the
round's binding in the epoch log (and its absence everywhere else), and the derivation
of a result from the published plan and votes. The lifecycle, the evidence builder and
the auditor are tried end to end in tests/integration/test_dubbing_listening_round.py."""

from __future__ import annotations

import hashlib
import random
from datetime import datetime, timezone
from typing import Any

import pytest

from vidaio.audit.commitments import COMMITMENT_DOMAIN
from vidaio.competition.economic_result import (
    CompetitionEconomicResultError,
    ListeningEvidence,
    derive_competition_economics,
    derive_competition_result,
)
from vidaio.competition.listening import (
    Ballot,
    Finalist,
    ListeningPlan,
    ListeningVotes,
    PlanDraw,
    PlanItem,
    PlanMix,
    automatic_order,
    items_heard,
    label_commitment,
    listening_places,
    plan_identity_problems,
    podium,
    select_finalists,
)
from vidaio.epoch import log as epoch_log
from vidaio.epoch.log import (
    CompetitionAuditItem,
    CompetitionAuditSubject,
    CompetitionInput,
    CompetitionListeningInput,
    CompetitionRulesInput,
    EpochLogInvalid,
)
from vidaio.tokenomics.breakthrough import podium_contenders, resolve_reward_window, result_kind, winner
from vidaio.tokenomics.config import TokenomicsConfig
from vidaio.tokenomics.state import (
    CompetitionResult,
    CompetitionRules,
    ContenderResult,
    EmissionState,
    RewardWindowState,
    result_order_key,
)

AT = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
SECRET = "5" * 64
MANIFEST = "7" * 64
COMPETITION = "comp-dubbing-paid"
RULES = {"crown_margin": 0.05, "crown_min_score": 0.70, "podium_min_score": 0.30}
LISTENERS = ("L1", "L2", "L3")
ASPECTS = ("timing", "voice")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _old_key(contender: ContenderResult) -> tuple[float, str, int]:
    """The order every result had before listening places existed."""
    return (-contender.score, contender.hotkey, contender.uid)


def _result(contenders: list[ContenderResult], **rules: Any) -> CompetitionResult:
    return CompetitionResult(
        competition_id=COMPETITION, track="dubbing", cycle=3, applied_at=AT,
        contenders=tuple(contenders), baseline_score=None, baseline_version=None,
        baseline_artifact_digest=None, rules=CompetitionRules(**{**RULES, **rules}),
    )  # fmt: skip


# --- the order of a result ----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_without_places_the_order_is_exactly_the_score_order(seed):
    rng = random.Random(seed)
    contenders = [
        ContenderResult(hotkey=f"hk-{rng.randrange(1000):03d}-{n}", uid=n,
                        score=rng.choice([0.0, 0.25, 0.5, 0.5, 0.75, 1.0]))
        for n in rng.sample(range(200), rng.randrange(1, 12))
    ]  # fmt: skip
    rng.shuffle(contenders)
    result = _result(contenders)
    assert list(result.contenders) == sorted(contenders, key=_old_key)
    assert [result_order_key(c)[2:] for c in result.contenders] == [_old_key(c) for c in result.contenders]


def test_placed_contenders_come_first_by_place_and_the_rest_by_score():
    contenders = [
        ContenderResult(hotkey="hk-a", uid=1, score=0.95),
        ContenderResult(hotkey="hk-b", uid=2, score=0.60, listening_place=1),
        ContenderResult(hotkey="hk-c", uid=3, score=0.80, listening_place=2),
        ContenderResult(hotkey="hk-d", uid=4, score=0.99),
    ]
    assert [c.hotkey for c in _result(contenders).contenders] == ["hk-b", "hk-c", "hk-d", "hk-a"]


@pytest.mark.parametrize("places", [(1, 1), (2, 3), (0,), (2,)])
def test_places_are_one_two_three_once_each(places):
    with pytest.raises(ValueError):
        _result([
            ContenderResult(hotkey=f"hk-{n}", uid=n, score=0.5, listening_place=place)
            for n, place in enumerate(places)
        ])  # fmt: skip


def test_the_paid_places_are_a_prefix_of_the_order_and_a_gap_is_refused():
    # a placed finalist cleared the floor: the qualifying contenders stay a prefix
    good = _result([
        ContenderResult(hotkey="hk-a", uid=1, score=0.40, listening_place=1),
        ContenderResult(hotkey="hk-b", uid=2, score=0.90, listening_place=2),
        ContenderResult(hotkey="hk-c", uid=3, score=0.35),
        ContenderResult(hotkey="hk-d", uid=4, score=0.10),
    ])  # fmt: skip
    assert [c.hotkey for c in podium_contenders(good)] == ["hk-a", "hk-b", "hk-c"]
    # a placed contender under the floor above qualifying ones would pay past a gap
    bad = _result([
        ContenderResult(hotkey="hk-a", uid=1, score=0.10, listening_place=1),
        ContenderResult(hotkey="hk-b", uid=2, score=0.90),
    ])  # fmt: skip
    with pytest.raises(ValueError, match="not a prefix"):
        podium_contenders(bad)


def test_the_crown_follows_the_listening_winners_own_score():
    config = TokenomicsConfig(competition_emissions_enabled=True)
    contenders = [
        ContenderResult(hotkey="hk-a", uid=1, score=0.95, listening_place=2),
        ContenderResult(hotkey="hk-b", uid=2, score=0.60, listening_place=1),
    ]
    placed = _result(contenders)
    # the listeners' winner scored under crown_min_score: a podium window, never a crown
    assert winner(placed).hotkey == "hk-b" and result_kind(config, placed) is EmissionState.PODIUM
    window = resolve_reward_window(config, RewardWindowState(), placed)
    assert window.kind is EmissionState.PODIUM and window.podium_hotkeys == ("hk-b", "hk-a")
    assert window.winner_score == 0.60
    # the same entries without places: the automatic winner crowns
    plain = _result([ContenderResult(hotkey=c.hotkey, uid=c.uid, score=c.score) for c in contenders])
    assert winner(plain).hotkey == "hk-a" and result_kind(config, plain) is EmissionState.CROWN


# --- the binding in the epoch log -------------------------------------------------------------


def _items(count: int = 2) -> tuple[CompetitionAuditItem, ...]:
    return tuple(
        CompetitionAuditItem(
            challenge_id=f"chal-{index}", item_id=f"item-{index}",
            threshold_commitment=_digest(f"threshold {index}"), item_index=index,
            input_sha256=_digest(f"served {index}"), reference_sha256=_digest(f"scoring {index}"),
            item_commitment=_digest(f"commitment {index}"), dubbing_language="es",
        )
        for index in range(count)
    )  # fmt: skip


def _subject(hotkey: str, uid: int, packets: tuple[str, ...]) -> CompetitionAuditSubject:
    return CompetitionAuditSubject(
        subject_id=f"contender:{hotkey}", role="contender", uid=uid, hotkey=hotkey,
        execution_image_digest=_digest(f"image {hotkey}"), packet_digests=packets,
        audit_bundle_digests=tuple(_digest(f"bundle {p}") for p in packets),
        submission_archive_digest=_digest(f"archive {hotkey}"), submission_archive_bytes=64,
        repo_url=f"https://example.invalid/{hotkey}/entry", commit_sha=f"{uid:040x}",
        tree_sha=f"{uid + 1000:040x}",
    )  # fmt: skip


def _input(
    subjects: list[CompetitionAuditSubject],
    *,
    listening: CompetitionListeningInput | None = None,
    track: str = "dubbing",
    **rules: Any,
) -> CompetitionInput:
    root = _digest("root")
    payload = f"{COMMITMENT_DOMAIN}:competition:{root}".encode("ascii")
    items = _items()
    if track != "dubbing":
        items = tuple(
            item.model_copy(update={"dubbing_language": None, "input_sha256": None,
                                    "reference_sha256": None, "item_commitment": None})
            for item in items
        )  # fmt: skip
    return CompetitionInput(
        competition_id=COMPETITION, track=track, cycle=3, completed_at=AT, applied_at=AT,
        manifest_digest=MANIFEST, commitment_root=root, anchor_netuid=85,
        anchor_payload_hex=payload.hex(), anchor_payload_digest=hashlib.sha256(payload).hexdigest(),
        anchor_block=10, anchor_block_hash=_digest("block"), anchor_finalized_block=11,
        baseline_version=None, baseline_artifact_digest=None, baseline_artifact_bytes=None,
        baseline_execution_image_digest=None, baseline_provenance_digest=None,
        baseline_provenance_bytes=None, rules=CompetitionRulesInput(**{**RULES, **rules}),
        items=items, subjects=tuple(subjects), listening=listening,
    )  # fmt: skip


def test_the_round_is_bound_only_where_there_is_one():
    subjects = [_subject("hk-a", 1, (_digest("a0"), _digest("a1")))]
    plain = _input(subjects)
    # every competition without a round: no key, and the bytes it always had
    assert "listening" not in plain._canonical_obj()
    assert plain._canonical_obj() == plain.model_copy(update={"listening": None})._canonical_obj()
    bound = CompetitionListeningInput(
        finalists=3, min_listeners=3, plan_digest=_digest("plan"), plan_bytes=10, outcome="no_votes"
    )
    with_round = _input(subjects, listening=bound)
    assert with_round._canonical_obj()["listening"] == {
        "finalists": 3, "min_listeners": 3, "plan_digest": _digest("plan"), "plan_bytes": 10,
        "votes_digest": None, "votes_bytes": None, "outcome": "no_votes",
    }  # fmt: skip
    # a round that draws its items says how many; one that hears every item has no key at
    # all, so its bytes are the ones it had before draws existed
    drawn = _input(subjects, listening=bound.model_copy(update={"items_per_language": 6}))
    assert drawn._canonical_obj()["listening"] == {**with_round._canonical_obj()["listening"], "items_per_language": 6}
    assert bound.model_copy(update={"items_per_language": None})._canonical_obj() == bound._canonical_obj()
    assert {k: v for k, v in with_round._canonical_obj().items() if k != "listening"} == plain._canonical_obj()
    # only a dubbing competition has a round
    with pytest.raises(EpochLogInvalid, match="only a dubbing competition"):
        _input(subjects, listening=bound, track="compression")


@pytest.mark.parametrize(
    "fields",
    [
        dict(plan_digest=None, plan_bytes=None, outcome="no_votes"),  # no plan, a round anyway
        dict(plan_digest="1" * 64, plan_bytes=None, outcome="no_votes"),
        dict(plan_digest="1" * 64, plan_bytes=5, outcome="no_plan"),
        dict(plan_digest="1" * 64, plan_bytes=5, outcome="votes"),  # decided without votes
        dict(plan_digest="1" * 64, plan_bytes=5, votes_digest="2" * 64, votes_bytes=5, outcome="no_votes"),
        dict(plan_digest=None, plan_bytes=None, votes_digest="2" * 64, votes_bytes=5, outcome="no_plan"),
    ],
)
def test_a_binding_that_does_not_hold_together_is_refused(fields):
    with pytest.raises((EpochLogInvalid, ValueError)):
        CompetitionListeningInput(finalists=3, min_listeners=3, **fields)


def test_a_place_is_written_only_where_there_is_one():
    contenders = (
        ContenderResult(hotkey="hk-a", uid=1, score=0.9),
        ContenderResult(hotkey="hk-b", uid=2, score=0.5, listening_place=1),
    )
    assert epoch_log._contender_obj(contenders[0]) == {"hotkey": "hk-a", "uid": 1, "score": 0.9}
    assert epoch_log._contender_obj(contenders[1])["listening_place"] == 1
    result = _result(list(contenders))
    again = epoch_log._competition_from_obj(epoch_log._competition_obj(result))
    assert again == result and [c.listening_place for c in again.contenders] == [1, None]


# --- the derivation --------------------------------------------------------------------------


class Round:
    """A dubbing competition of two items with its candidates, a plan made from them and
    the listeners' sheets. ``entries``: hotkey -> (uid, coldkey, (score item 0, item 1));
    ``gone``: hotkeys that are candidates but no subject of the result (no longer
    registered at the close)."""

    def __init__(self, entries: dict[str, tuple[int | None, str | None, tuple[float, float]]], *,
                 gone: set[str] = frozenset(), excluded: set[str] = frozenset(), finalists: int = 3,
                 registered_later: set[str] = frozenset()) -> None:  # fmt: skip
        self.packets = {
            hotkey: (_digest(f"{hotkey} 0"), _digest(f"{hotkey} 1")) for hotkey in entries
        }
        self.scores = {
            self.packets[hotkey][index]: value
            for hotkey, (_uid, _ck, values) in entries.items()
            for index, value in enumerate(values)
        }
        self.candidates = automatic_order(
            Finalist(hotkey=hotkey, uid=uid, coldkey=coldkey, score=sum(values) / 2,
                     packet_digests=self.packets[hotkey],
                     audit_bundle_digests=tuple(_digest(f"bundle {p}") for p in self.packets[hotkey]),
                     output_digests=(_digest(f"output {hotkey} 0"), _digest(f"output {hotkey} 1")),
                     # enrolment facts: known whether or not the entry is registered
                     repo_account=f"example.invalid/{hotkey}",
                     tree_sha=f"{(uid if uid is not None else 900 + n) + 1000:040x}")
            for n, (hotkey, (uid, coldkey, values)) in enumerate(entries.items())
        )  # fmt: skip
        self.finalist_seats = finalists
        self.finalists = select_finalists(self.candidates, count=finalists, podium_min_score=RULES["podium_min_score"])
        # an entry that was not registered when the plan was made is in no result, unless
        # ``registered_later`` says it is registered at the close
        self.subjects = [
            _subject(hotkey, uid if uid is not None else 900 + n, self.packets[hotkey]).model_copy(
                update={"dedup_excluded": hotkey in excluded}
            )
            for n, (hotkey, (uid, _ck, _values)) in enumerate(entries.items())
            if hotkey not in gone and (uid is not None or hotkey in registered_later)
        ]
        self.gone = gone | {h for h, (uid, _ck, _v) in entries.items() if uid is None and h not in registered_later}
        self.plan = ListeningPlan(
            competition_id=COMPETITION, manifest_sha256=MANIFEST, aspects=ASPECTS,
            finalists=self.finalists, candidates=self.candidates, census_block=99,
            items=[PlanItem(item_index=i, item_commitment=_digest(f"commitment {i}"), language="es")
                   for i in range(2)],
            mixes=[PlanMix(hotkey=f.hotkey, item_index=i, mix_sha256=_digest(f"mix {f.hotkey} {i}"),
                           record_sha256=_digest(f"record {f.hotkey} {i}"))
                   for i in range(2) for f in self.finalists],
            listeners=LISTENERS, label_commitment=label_commitment(SECRET),
        )  # fmt: skip

    def votes(self, order: list[str], *, complete: int = 3) -> ListeningVotes:
        """Every listener puts the finalists in ``order`` (best first); only the first
        ``complete`` listeners score everything, the others leave one cell empty."""
        ballots = []
        heard = [item.item_index for item in self.plan.items]
        for n, listener in enumerate(LISTENERS):
            for item in heard:
                scores = {hotkey: {a: 5 - order.index(hotkey) for a in ASPECTS} for hotkey in order}
                if n >= complete and item == heard[-1]:
                    scores[order[0]] = {ASPECTS[0]: 3}
                ballots.append(Ballot(listener=listener, item_index=item, scores=scores))
        return ListeningVotes(
            competition_id=COMPETITION, plan_sha256=self.plan.digest(), label_secret=SECRET,
            aspects=ASPECTS, listeners=LISTENERS, ballots=ballots,
        )  # fmt: skip

    def evidence(self, votes: ListeningVotes | None, **changes: Any) -> tuple[CompetitionInput, ListeningEvidence]:
        plan = changes.pop("plan_bytes", self.plan.canonical_bytes())
        outcome = changes.pop("outcome", None) or podium(self.plan, votes, min_listeners=3).outcome
        votes_bytes = None if votes is None else votes.canonical_bytes()
        binding = CompetitionListeningInput(
            finalists=self.finalist_seats, min_listeners=3,
            items_per_language=changes.pop("items_per_language", None),
            plan_digest=hashlib.sha256(plan).hexdigest(), plan_bytes=len(plan),
            votes_digest=None if votes_bytes is None else hashlib.sha256(votes_bytes).hexdigest(),
            votes_bytes=None if votes_bytes is None else len(votes_bytes), outcome=outcome,
        )  # fmt: skip
        gone_scores = {
            digest: self.scores[digest] for hotkey in self.gone for digest in self.packets[hotkey]
        }
        evidence = ListeningEvidence(
            plan=plan, votes=votes_bytes, candidate_packet_scores=changes.pop("gone_scores", gone_scores)
        )
        return _input(self.subjects, listening=binding, **changes), evidence

    def packet_scores(self) -> dict[str, float]:
        return {d: s for d, s in self.scores.items() if not any(d in self.packets[g] for g in self.gone)}


ENTRIES = {
    "hk-a": (1, "ck-a", (0.9, 0.9)),
    "hk-a2": (2, "ck-a", (0.8, 1.0)),  # the same miner as hk-a: never a second finalist
    "hk-b": (3, "ck-b", (0.8, 0.8)),
    "hk-c": (4, "ck-c", (0.6, 0.6)),
    "hk-d": (5, "ck-d", (0.2, 0.2)),  # under the floor of 0.30
    "hk-e": (None, None, (1.0, 1.0)),  # not registered when the plan was made
}


def test_the_listeners_order_is_the_results_order_among_the_finalists():
    game = Round(ENTRIES)
    assert [f.hotkey for f in game.finalists] == ["hk-a", "hk-b", "hk-c"]  # one per coldkey, registered
    competition, evidence = game.evidence(game.votes(["hk-c", "hk-a", "hk-b"]))
    result = derive_competition_result(competition, game.packet_scores(), evidence)
    assert [(c.hotkey, c.listening_place) for c in result.contenders] == [
        ("hk-c", 1), ("hk-a", 2), ("hk-b", 3), ("hk-a2", None), ("hk-d", None)
    ]  # fmt: skip
    assert winner(result).hotkey == "hk-c"
    # the auditor runs the same function on the same files and gets the same result
    assert derive_competition_economics(competition, game.packet_scores(), evidence).result == result


@pytest.mark.parametrize(
    "case",
    ["too_few_listeners", "no_votes", "no_plan"],
)
def test_a_round_that_places_nobody_leaves_todays_order_exactly(case):
    game = Round(ENTRIES)
    votes = None if case != "too_few_listeners" else game.votes(["hk-c", "hk-a", "hk-b"], complete=2)
    competition, evidence = game.evidence(votes)
    if case == "no_plan":
        competition = competition.model_copy(update={"listening": CompetitionListeningInput(
            finalists=3, min_listeners=3, outcome="no_plan")})  # fmt: skip
        evidence = ListeningEvidence(plan=None)
    assert competition.listening.outcome == case
    result = derive_competition_result(competition, game.packet_scores(), evidence)
    # the same competition with no round at all, as every other track is derived
    today = derive_competition_result(
        competition.model_copy(update={"listening": None}), game.packet_scores()
    )
    assert result == today and all(c.listening_place is None for c in result.contenders)
    assert list(result.contenders) == sorted(result.contenders, key=_old_key)


def test_a_finalist_gone_from_the_census_is_skipped_and_its_score_is_recomputed():
    game = Round(ENTRIES, gone={"hk-a"})
    competition, evidence = game.evidence(game.votes(["hk-a", "hk-b", "hk-c"]))
    result = derive_competition_result(competition, game.packet_scores(), evidence)
    # hk-a won the round and is gone: the others keep their order, nobody takes its seat
    assert [(c.hotkey, c.listening_place) for c in result.contenders[:2]] == [("hk-b", 1), ("hk-c", 2)]
    # its score is computed from its own published packets, never taken from the plan
    without_a = {d: v for d, v in evidence.candidate_packet_scores.items() if d not in game.packets["hk-a"]}
    with pytest.raises(CompetitionEconomicResultError, match="packets of listening candidate 'hk-a' are missing"):
        derive_competition_result(competition, game.packet_scores(), ListeningEvidence(
            plan=evidence.plan, votes=evidence.votes, candidate_packet_scores=without_a))  # fmt: skip
    wrong = dict(evidence.candidate_packet_scores)
    wrong[game.packets["hk-a"][0]] = 0.1
    with pytest.raises(CompetitionEconomicResultError, match="states a score its packets do not give"):
        derive_competition_result(competition, game.packet_scores(), ListeningEvidence(
            plan=evidence.plan, votes=evidence.votes, candidate_packet_scores=wrong))  # fmt: skip
    with pytest.raises(CompetitionEconomicResultError, match="no gone candidate"):
        derive_competition_result(competition, game.packet_scores(), ListeningEvidence(
            plan=evidence.plan, votes=evidence.votes,
            candidate_packet_scores={**evidence.candidate_packet_scores, "9" * 64: 0.5}))  # fmt: skip


def test_a_drawn_plan_is_held_to_the_draw_its_block_gives():
    game = Round(ENTRIES)
    every = [(i, _digest(f"commitment {i}"), "es") for i in range(2)]
    draw = PlanDraw(items_per_language=1, at=AT, block=4321, block_hash=_digest("the draw's block"))
    (heard,) = items_heard(every, draw)
    (other,) = [item for item in every if item != heard]
    whole = game.plan  # the plan of the same round with both items heard

    def hearing(item: tuple[int, str, str], *, drawn: PlanDraw | None = draw) -> ListeningPlan:
        return ListeningPlan.model_validate({
            **whole.model_dump(by_alias=True), "draw": drawn,
            "items": [PlanItem(item_index=item[0], item_commitment=item[1], language=item[2])],
            "mixes": [m for m in whole.mixes if m.item_index == item[0]],
        })  # fmt: skip

    # the listeners hear the drawn item only, and their order is paid as on every round
    game.plan = hearing(heard)
    competition, evidence = game.evidence(game.votes(["hk-c", "hk-a", "hk-b"]), items_per_language=1)
    assert competition.listening._canonical_obj()["items_per_language"] == 1
    result = derive_competition_result(competition, game.packet_scores(), evidence)
    assert [(c.hotkey, c.listening_place) for c in result.contenders[:3]] == [("hk-c", 1), ("hk-a", 2), ("hk-b", 3)]
    # the candidates' scores still come from every item, not from the ones heard
    assert next(c for c in result.contenders if c.hotkey == "hk-a2").score == pytest.approx(0.9)
    # a plan that hears another item than its block's draw is refused, so is one whose
    # block draws another item, one without a draw or with another number where the
    # input draws, and a drawn one where the input hears every item
    reblocked = next(
        other_draw
        for other_draw in (draw.model_copy(update={"block_hash": _digest(f"block {n}")}) for n in range(64))
        if items_heard(every, other_draw) != (heard,)
    )
    for plan, drawn_by_input, match in (
        (hearing(other), 1, "items its draw's block gives"),
        (hearing(heard, drawn=reblocked), 1, "items its draw's block gives"),
        (hearing(heard, drawn=None), 1, r"draw is not the competition's \(None items per language against 1"),
        (hearing(heard, drawn=draw.model_copy(update={"items_per_language": 2})), 1,
         r"draw is not the competition's \(2 items per language against 1"),
        (hearing(heard), None, r"draw is not the competition's \(1 items per language against None"),
    ):  # fmt: skip
        game.plan = plan
        competition, evidence = game.evidence(game.votes(["hk-c", "hk-a", "hk-b"]), items_per_language=drawn_by_input)
        _refused(competition, game.packet_scores(), evidence, match)


def test_a_deduplicated_finalist_is_skipped_too():
    game = Round(ENTRIES, excluded={"hk-b"})
    competition, evidence = game.evidence(game.votes(["hk-b", "hk-c", "hk-a"]))
    result = derive_competition_result(competition, game.packet_scores(), evidence)
    assert [(c.hotkey, c.listening_place) for c in result.contenders[:2]] == [("hk-c", 1), ("hk-a", 2)]
    assert "hk-b" not in {c.hotkey for c in result.contenders}


def _refused(competition: CompetitionInput, scores: dict, evidence: ListeningEvidence | None, match: str) -> None:
    with pytest.raises(CompetitionEconomicResultError, match=match):
        derive_competition_result(competition, scores, evidence)


def test_nothing_of_a_round_is_taken_on_trust():
    game = Round(ENTRIES)
    votes = game.votes(["hk-c", "hk-a", "hk-b"])
    competition, evidence = game.evidence(votes)
    scores = game.packet_scores()
    # the files are the bound ones, both of them
    _refused(competition, scores, None, "plan and votes are required")
    _refused(competition, scores, ListeningEvidence(plan=evidence.plan + b" ", votes=evidence.votes), "not the one")
    _refused(competition, scores, ListeningEvidence(plan=evidence.plan, votes=None), "is missing")
    _refused(competition.model_copy(update={"listening": None}), scores, evidence, "without a listening round")
    # the outcome the input states is the one the files give
    stated, ev = game.evidence(votes, outcome="too_few_listeners")
    _refused(stated, scores, ev, "outcome is 'votes'")

    def with_plan(**changes: Any) -> tuple[CompetitionInput, ListeningEvidence]:
        dumped = {key: [x.model_dump() for x in value] for key, value in changes.items()}
        plan = ListeningPlan.model_validate({**game.plan.model_dump(by_alias=True), **dumped})
        forged = ListeningVotes.model_validate({**votes.model_dump(by_alias=True), "plan_sha256": plan.digest()})
        return game.evidence(forged, plan_bytes=plan.canonical_bytes(), outcome="votes")

    # a candidate whose stated score is not what its packets give
    bent = list(game.candidates)
    at = next(n for n, c in enumerate(bent) if c.hotkey == "hk-d")
    bent[at] = bent[at].model_copy(update={"score": 0.25})
    _refused(*with_plan(candidates=automatic_order(bent))[:1], scores, with_plan(candidates=automatic_order(bent))[1],
             "states a score its packets do not give")  # fmt: skip
    # finalists that the candidates do not give (hk-a2 put in place of hk-c)
    other = tuple(f for f in game.candidates if f.hotkey in ("hk-a", "hk-a2", "hk-b"))
    with pytest.raises(Exception):
        with_plan(finalists=other)  # one per coldkey is part of the plan's own form
    swap = tuple(f for f in game.candidates if f.hotkey in ("hk-a", "hk-b", "hk-d"))
    competition_s, evidence_s = with_plan(
        finalists=swap,
        mixes=tuple(PlanMix(hotkey=f.hotkey, item_index=i, mix_sha256=_digest(f"m {f.hotkey} {i}"),
                            record_sha256=_digest(f"r {f.hotkey} {i}"))
                    for i in range(2) for f in swap),
    )  # fmt: skip
    with pytest.raises(CompetitionEconomicResultError):
        derive_competition_result(competition_s, scores, evidence_s)
    # a contender of the result that is no candidate of the plan
    missing = tuple(c for c in game.candidates if c.hotkey != "hk-d")
    _refused(*with_plan(candidates=missing)[:1], scores, with_plan(candidates=missing)[1], "no candidates")
    # a candidate that names other packets than its subject
    moved = tuple(c.model_copy(update={"packet_digests": tuple(reversed(c.packet_digests))})
                  if c.hotkey == "hk-d" else c for c in game.candidates)  # fmt: skip
    _refused(*with_plan(candidates=moved)[:1], scores, with_plan(candidates=moved)[1], "other packets")


def test_a_relative_podium_margin_cannot_choose_finalists():
    game = Round(ENTRIES)
    competition, evidence = game.evidence(game.votes(["hk-c", "hk-a", "hk-b"]))
    relative = competition.model_copy(
        update={"rules": competition.rules.model_copy(update={"podium_min_margin": 0.0})}
    )
    _refused(relative, game.packet_scores(), evidence, "absolute floor")


def test_a_plans_coldkeys_are_held_against_the_census():
    game = Round(ENTRIES)
    census = {"hk-a": "ck-a", "hk-b": "ck-b", "hk-c": "ck-other", "hk-e": "ck-e"}
    # hk-e was not registered when the plan was made: nothing to compare
    assert plan_identity_problems(game.plan, census) == [
        "candidate 'hk-c' has coldkey 'ck-c' in the plan and 'ck-other'"
    ]


def test_places_come_only_from_a_round_the_listeners_decided():
    game = Round(ENTRIES)
    present = {"hk-a", "hk-b", "hk-c"}
    decided, places = listening_places(game.plan, game.votes(["hk-b", "hk-c", "hk-a"]), min_listeners=3, present=present)
    assert decided.outcome == "votes" and places == {"hk-b": 1, "hk-c": 2, "hk-a": 3}
    void, none = listening_places(game.plan, game.votes(["hk-b", "hk-c", "hk-a"], complete=2),
                                  min_listeners=3, present=present)  # fmt: skip
    assert void.outcome == "too_few_listeners" and none == {}
    _outcome, partial = listening_places(game.plan, game.votes(["hk-b", "hk-c", "hk-a"]), min_listeners=3,
                                         present={"hk-a", "hk-c"})  # fmt: skip
    assert partial == {"hk-c": 1, "hk-a": 2}


def test_a_registered_contender_listed_as_unregistered_voids_the_round():
    # the plan's maker leaves the automatic winner out of its chain read: it is listed as
    # unregistered, cannot be a finalist, and is a registered contender at the close.
    # Nothing shows who was registered at the plan's block, so the round is void and the
    # automatic order (hk-e first) stands
    game = Round(ENTRIES, registered_later={"hk-e"})
    assert "hk-e" not in {f.hotkey for f in game.finalists}
    competition, evidence = game.evidence(game.votes(["hk-c", "hk-a", "hk-b"]), outcome="identities_unproven")
    result = derive_competition_result(competition, game.packet_scores(), evidence)
    today = derive_competition_result(competition.model_copy(update={"listening": None}), game.packet_scores())
    assert result == today and result.contenders[0].hotkey == "hk-e"
    # stating the listeners' outcome instead is refused
    stated, ev = game.evidence(game.votes(["hk-c", "hk-a", "hk-b"]), outcome="votes")
    _refused(stated, game.packet_scores(), ev, "outcome is 'identities_unproven'")
    # a uid other than the one registered at the close is the same
    game = Round(ENTRIES)
    moved = tuple(c.model_copy(update={"uid": 77}) if c.hotkey == "hk-b" else c for c in game.candidates)
    plan = game.plan.model_copy(update={"candidates": automatic_order(moved),
                                        "finalists": tuple(f.model_copy(update={"uid": 77}) if f.hotkey == "hk-b" else f
                                                           for f in game.finalists)})  # fmt: skip
    game.plan = ListeningPlan.model_validate(plan.model_dump(by_alias=True))
    competition, evidence = game.evidence(None, outcome="identities_unproven")
    assert derive_competition_result(competition, game.packet_scores(), evidence) == derive_competition_result(
        competition.model_copy(update={"listening": None}), game.packet_scores())


def test_the_plans_items_are_the_competitions():
    game = Round(ENTRIES)
    other = game.plan.model_copy(update={"items": tuple(
        i.model_copy(update={"language": "fr"}) if i.item_index == 1 else i for i in game.plan.items)})
    game.plan = ListeningPlan.model_validate(other.model_dump(by_alias=True))
    competition, evidence = game.evidence(None, outcome="no_votes")
    _refused(competition, game.packet_scores(), evidence, "items are not the competition's")


def test_a_seat_never_goes_to_an_entry_the_results_deduplication_drops():
    # a miner re-enters with a better entry under a new hotkey (a higher uid), its first
    # entry still enrolled: the result keeps the first (lowest uid), so the re-entry is
    # no finalist and the next miner is heard instead
    from vidaio.competition.economic_result import CompetitionDedupCandidate, competition_dedup_losers

    entries = {
        "hk-old": (1, "ck-m", (0.6, 0.6)),
        "hk-new": (9, "ck-m", (0.95, 0.95)),
        "hk-b": (3, "ck-b", (0.9, 0.9)),
        "hk-c": (4, "ck-c", (0.85, 0.85)),
        "hk-d": (5, "ck-d", (0.8, 0.8)),
    }
    losers = competition_dedup_losers(tuple(
        CompetitionDedupCandidate(subject_id=f"contender:{h}", uid=u, coldkey=ck, ip=f"203.0.113.{u}",
                                  output_digests=(h,), repo_account=f"example.invalid/{h}", tree_sha=None)
        for h, (u, ck, _s) in entries.items()
    ))  # fmt: skip
    assert losers == {"contender:hk-new"}
    game = Round(entries, excluded={h for h in entries if f"contender:{h}" in losers})
    assert [f.hotkey for f in game.finalists] == ["hk-b", "hk-c", "hk-d"]
    competition, evidence = game.evidence(game.votes(["hk-d", "hk-c", "hk-b"]))
    result = derive_competition_result(competition, game.packet_scores(), evidence)
    assert [(c.hotkey, c.listening_place) for c in result.contenders[:3]] == [("hk-d", 1), ("hk-c", 2), ("hk-b", 3)]
