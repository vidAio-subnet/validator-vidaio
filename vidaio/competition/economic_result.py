"""Pure derivation of auditable competition economics from committed packet scores.

This module deliberately performs no I/O and trusts no stored aggregate.  Its only
score input is the top-level score independently recovered for every packet digest
committed by :class:`vidaio.epoch.log.CompetitionInput`.  Exact digest coverage and
the full subject-by-item matrix are prerequisites; malformed or partial evidence
cannot produce an earning result.
"""

from __future__ import annotations

import hashlib
import math
import numbers
from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping
from urllib.parse import urlsplit

from vidaio.epoch.log import CompetitionInput
from vidaio.tokenomics.breakthrough import qualifies_for_podium
from vidaio.tokenomics.rank_curve import dedup_ip_key
from vidaio.tokenomics.state import (
    CompetitionResult,
    CompetitionRules,
    ContenderResult,
    result_order_key,
)


class CompetitionEconomicResultError(ValueError):
    """Committed competition scores cannot derive one canonical economic result."""


@dataclass(frozen=True, slots=True)
class SubjectAggregate:
    """Score independently derived for one committed audit subject.

    ``score`` is what ranks: the arithmetic mean of the packet scores (``quality``),
    times the speed multiplier when the anchored rules carry a speed term.
    """

    subject_id: str
    role: str
    uid: int | None
    hotkey: str | None
    score: float
    quality: float | None = None
    run_seconds: float | None = None
    speed_score: float | None = None
    #: share of the subject's items that scored 0, when the anchored rules limit it
    failed_fraction: float | None = None


@dataclass(frozen=True, slots=True)
class CompetitionEconomicDerivation:
    """Canonical tokenomics result plus the means used to construct it."""

    result: CompetitionResult
    subject_aggregates: tuple[SubjectAggregate, ...]
    #: None for a competition anchored without an executable baseline.
    baseline_score: float | None

    def aggregate_by_subject_id(self) -> dict[str, float]:
        """Return a fresh subject-id -> mean view for logs/tests/diagnostics."""
        return {
            aggregate.subject_id: aggregate.score
            for aggregate in self.subject_aggregates
        }


@dataclass(frozen=True, slots=True)
class CompetitionDedupCandidate:
    """Close-census, repository-account and exact-output identity for one payable
    contender."""

    subject_id: str
    uid: int
    coldkey: str
    ip: str
    output_digests: tuple[str, ...]
    #: :func:`repo_account_key` of the enrolled repository (None = no account).
    repo_account: str | None = None
    #: Git tree SHA of the enrolled commit (None = unknown).
    tree_sha: str | None = None


def repo_account_key(repo_url: str | None) -> str | None:
    """The hosting account a repository URL belongs to, as ``host/owner`` (lowercase),
    or None when the URL names no owner and repository.

    Entries enrolled from repositories of the same account count as one operator in
    :func:`competition_dedup_losers`, whatever coldkeys and hotkeys they use.
    """
    if not repo_url:
        return None
    try:
        parts = urlsplit(repo_url.strip())
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    segments = [segment for segment in parts.path.split("/") if segment]
    if not host or len(segments) < 2:
        return None
    return f"{host}/{segments[0].lower()}"


def competition_dedup_losers(
    candidates: tuple[CompetitionDedupCandidate, ...],
) -> frozenset[str]:
    """Lowest uid wins each advertised-IP, coldkey, repository-account, source-tree
    and exact-output slot.

    The scan deliberately mirrors inference dedup. Unspecified addresses are not a
    shared identity, while a byte-identical full output matrix is: later contenders
    cannot occupy a second podium/crown slot with the same solution output. One
    operator enrolling several repositories of one account (any coldkeys) likewise
    holds a single slot, and so does one source tree enrolled from several accounts
    (forks of one solution whose outputs were made to differ by a byte).
    """
    seen_ips: set[str] = set()
    seen_coldkeys: set[str] = set()
    seen_accounts: set[str] = set()
    seen_trees: set[str] = set()
    seen_outputs: set[tuple[str, ...]] = set()
    losers: set[str] = set()
    for candidate in sorted(candidates, key=lambda value: value.uid):
        if not candidate.output_digests:
            raise CompetitionEconomicResultError(
                f"competition contender {candidate.subject_id!r} has no output matrix"
            )
        ip_key = dedup_ip_key(candidate.ip)
        account = candidate.repo_account
        tree = None if not candidate.tree_sha else candidate.tree_sha.lower()
        if (
            (ip_key is not None and ip_key in seen_ips)
            or candidate.coldkey in seen_coldkeys
            or (account is not None and account in seen_accounts)
            or (tree is not None and tree in seen_trees)
            or candidate.output_digests in seen_outputs
        ):
            losers.add(candidate.subject_id)
            continue
        if ip_key is not None:
            seen_ips.add(ip_key)
        seen_coldkeys.add(candidate.coldkey)
        if account is not None:
            seen_accounts.add(account)
        if tree is not None:
            seen_trees.add(tree)
        seen_outputs.add(candidate.output_digests)
    return frozenset(losers)


def speed_score(
    run_seconds: float, *, inserted_frames: float, fast_spf: float, slow_spf: float
) -> float:
    """Speed credit in [0, 1] from a measured run time (log scale: every 2x faster is
    worth the same). ``spf`` = seconds per inserted frame; 1 at or under ``fast_spf``,
    0 at or over ``slow_spf``. ``inserted_frames`` is the anchored unit count
    (``speed_units``): produced frames, or seconds of clip on the dubbing track."""
    for name, value in (("run_seconds", run_seconds), ("fast_spf", fast_spf), ("slow_spf", slow_spf)):
        if not math.isfinite(value) or value < 0:
            raise CompetitionEconomicResultError(f"{name} must be finite and >= 0, got {value!r}")
    if inserted_frames < 1 or not 0 < fast_spf < slow_spf:
        raise CompetitionEconomicResultError("speed term needs inserted_frames >= 1 and 0 < fast_spf < slow_spf")
    spf = run_seconds / inserted_frames
    if spf <= fast_spf:
        return 1.0
    if spf >= slow_spf:
        return 0.0
    return math.log(slow_spf / spf) / math.log(slow_spf / fast_spf)


def speed_adjusted_score(quality: float, speed: float, *, weight: float) -> float:
    """``quality * (1 - weight + weight * speed)``, clamped to [0, 1]."""
    return min(1.0, max(0.0, quality * (1.0 - weight + weight * speed)))


def _required_packet_digests(competition: CompetitionInput) -> tuple[str, ...]:
    expected_items = len(competition.items)
    digests: list[str] = []
    for subject in competition.subjects:
        observed = len(subject.packet_digests)
        if observed != expected_items:
            raise CompetitionEconomicResultError(
                f"competition subject {subject.subject_id!r} has {observed} score "
                f"packet(s), expected exactly {expected_items} (one per audit item)"
            )
        digests.extend(subject.packet_digests)
    if len(set(digests)) != len(digests):
        raise CompetitionEconomicResultError(
            "competition packet digests must be unique across audit subjects"
        )
    return tuple(digests)


def _validated_score(digest: str, value: object) -> float:
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        raise CompetitionEconomicResultError(
            f"packet {digest!r} has a non-numeric top-level score {value!r}"
        )
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise CompetitionEconomicResultError(
            f"packet {digest!r} score must be finite and within [0, 1], got {value!r}"
        )
    return score


def aggregate_subject_scores(
    competition: CompetitionInput,
    packet_scores: Mapping[str, float],
) -> tuple[SubjectAggregate, ...]:
    """Validate exact evidence coverage and derive every subject's arithmetic mean.

    Mapping insertion order is irrelevant.  Subject order follows the committed
    ``CompetitionInput`` only for diagnostic stability; economic contender order is
    derived separately from score/hotkey/uid.
    """
    if not isinstance(competition, CompetitionInput):
        raise CompetitionEconomicResultError(
            "competition must be a validated CompetitionInput"
        )
    if not isinstance(packet_scores, Mapping):
        raise CompetitionEconomicResultError("packet_scores must be a digest mapping")

    required = _required_packet_digests(competition)
    expected = set(required)
    supplied = set(packet_scores)
    if supplied != expected:
        missing = sorted(expected - supplied)
        extra = sorted(repr(value) for value in supplied - expected)
        raise CompetitionEconomicResultError(
            f"competition packet score coverage mismatch: missing={missing}, extra={extra}"
        )

    validated = {
        digest: _validated_score(digest, packet_scores[digest]) for digest in required
    }
    rules = getattr(competition, "rules", None)
    aggregates: list[SubjectAggregate] = []
    for subject in competition.subjects:
        values = [validated[digest] for digest in subject.packet_digests]
        score, quality, speed, failed_fraction = economic_score(
            values, subject.run_seconds, rules, what=subject.subject_id
        )
        aggregates.append(
            SubjectAggregate(
                subject_id=subject.subject_id,
                role=subject.role,
                uid=subject.uid,
                hotkey=subject.hotkey,
                score=score,
                quality=quality,
                run_seconds=subject.run_seconds,
                speed_score=speed,
                failed_fraction=failed_fraction,
            )
        )
    return tuple(aggregates)


def economic_score(
    values: list[float], run_seconds: float | None, rules: object | None, *, what: str
) -> tuple[float, float, float | None, float | None]:
    """(score, quality, speed, failed fraction) of one entry from its packet scores in
    item order: the arithmetic mean, the speed term when the rules carry one, and 0 past
    the failed-item limit. The one definition of an entry's automatic score."""
    timed = rules is not None and rules.has_speed_term
    failed_limit = None if rules is None else getattr(rules, "max_failed_item_fraction", None)
    quality = math.fsum(values) / len(values)
    score, speed = quality, None
    failed_fraction = None
    if failed_limit is not None:
        failed_fraction = sum(1 for value in values if value == 0.0) / len(values)
    if timed:
        if run_seconds is None:
            raise CompetitionEconomicResultError(
                f"competition subject {what!r} has no measured run time"
            )
        speed = speed_score(
            run_seconds,
            inserted_frames=rules.speed_units,
            fast_spf=rules.speed_fast_spf,
            slow_spf=rules.speed_slow_spf,
        )
        score = speed_adjusted_score(quality, speed, weight=rules.speed_weight)
    if failed_fraction is not None and failed_fraction > failed_limit:
        # Too many failed items: the subject keeps its committed identity in the
        # result but ranks with 0, below the anchored podium_min_score (> 0).
        score = 0.0
    return score, quality, speed, failed_fraction


def _single_role(
    subjects: tuple[SubjectAggregate, ...],
    role: str,
    *,
    required: bool,
) -> SubjectAggregate | None:
    matches = [subject for subject in subjects if subject.role == role]
    expected = "exactly one" if required else "at most one"
    if (required and len(matches) != 1) or (not required and len(matches) > 1):
        raise CompetitionEconomicResultError(
            f"an economic competition requires {expected} {role!r} subject; "
            f"found {len(matches)}"
        )
    return matches[0] if matches else None


def _contender_result(
    subject: SubjectAggregate, listening_place: int | None = None
) -> ContenderResult:
    if subject.uid is None or not subject.hotkey:
        raise CompetitionEconomicResultError(
            f"contender subject {subject.subject_id!r} has no payable uid/hotkey identity"
        )
    return ContenderResult(
        hotkey=subject.hotkey,
        uid=subject.uid,
        score=subject.score,
        listening_place=listening_place,
    )


@dataclass(frozen=True, slots=True)
class ListeningEvidence:
    """The published files a competition's listening round is decided from.

    ``plan`` and ``votes`` are the exact bytes the competition input binds by digest
    (``None`` where it binds none). ``candidate_packet_scores`` are the top-level scores
    of the packets of every plan candidate that is not a subject of the input (an entry
    gone from the close-block census since the plan was made): its automatic score is
    computed again from them, never taken from the plan. Whoever supplies them has
    checked that they are this competition's packets of that entry
    (vidaio/competition/listening_evidence.py); a gone candidate's registration at the
    plan's block is still the plan maker's word."""

    plan: bytes | None
    votes: bytes | None = None
    candidate_packet_scores: Mapping[str, float] = field(default_factory=dict)


def _bound_file(data: bytes | None, digest: str | None, size: int | None, what: str) -> bytes | None:
    if digest is None:
        if data is not None:
            raise CompetitionEconomicResultError(
                f"a {what} was supplied that the competition input does not bind"
            )
        return None
    if data is None:
        raise CompetitionEconomicResultError(f"the {what} the competition input binds is missing")
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise CompetitionEconomicResultError(
            f"the {what} is not the one the competition input binds"
        )
    return data


def _listening_places(
    competition: CompetitionInput,
    aggregates: tuple[SubjectAggregate, ...],
    evidence: ListeningEvidence | None,
) -> dict[str, int]:
    """{hotkey: place} that the competition's listening round gives, from its published
    plan and votes; empty when the round placed nobody (no plan, no votes, a void
    round, one not needed) and on every competition without a round.

    Everything is recomputed: every candidate's automatic score from its packets, the
    finalists from the candidates (``select_finalists``), the items heard (every item,
    or the draw the plan's block gives), the votes against the plan, the podium, the
    outcome the input states, and the places of the finalists that are still in the
    result."""
    committed = getattr(competition, "listening", None)
    if committed is None:
        if evidence is not None:
            raise CompetitionEconomicResultError(
                "listening evidence was supplied for a competition without a listening round"
            )
        return {}
    if evidence is None:
        raise CompetitionEconomicResultError(
            "the competition has a listening round: its plan and votes are required"
        )
    from vidaio.competition import listening as rounds

    plan_bytes = _bound_file(evidence.plan, committed.plan_digest, committed.plan_bytes, "listening plan")
    votes_bytes = _bound_file(
        evidence.votes, committed.votes_digest, committed.votes_bytes, "listening votes file"
    )
    if plan_bytes is None:
        if evidence.candidate_packet_scores:
            raise CompetitionEconomicResultError("candidate packets were supplied without a plan")
        return {}
    try:
        plan = rounds.load_plan(plan_bytes)
        votes = None if votes_bytes is None else rounds.load_votes(votes_bytes)
    except rounds.ListeningError as exc:
        raise CompetitionEconomicResultError(f"the listening files cannot be read: {exc}") from exc
    if (
        plan.competition_id != competition.competition_id
        or plan.manifest_sha256 != competition.manifest_digest
    ):
        raise CompetitionEconomicResultError("the listening plan is of another competition")
    rules = getattr(competition, "rules", None)
    if rules is not None and rules.podium_min_margin is not None:
        raise CompetitionEconomicResultError(
            "a listening round takes its finalists by the absolute floor: the rules carry "
            "a relative podium margin"
        )
    if not plan.candidates:
        raise CompetitionEconomicResultError(
            "the listening plan lists no candidates: its finalists cannot be chosen again"
        )
    if len(plan.finalists) > committed.finalists or len(plan.listeners) < committed.min_listeners:
        raise CompetitionEconomicResultError(
            "the listening plan has more finalists or fewer listeners than the competition allows"
        )
    # the draw the input binds (the manifest's, as the evidence and the auditor hold it)
    # is the plan's: a plan that hears every item where the input draws, or draws another
    # number, is not this round's plan
    wanted = getattr(committed, "items_per_language", None)
    drawn = None if plan.draw is None else plan.draw.items_per_language
    if drawn != wanted:
        raise CompetitionEconomicResultError(
            "the listening plan's draw is not the competition's "
            f"({drawn} items per language against {wanted}; None: every item)"
        )
    every = [(i.item_index, i.item_commitment, i.dubbing_language) for i in competition.items]
    listed = [(i.item_index, i.item_commitment, i.language) for i in plan.items]
    if plan.draw is None and listed != every:
        raise CompetitionEconomicResultError(
            "the listening plan's items are not the competition's, in order"
        )
    # a drawn plan's items are the draw its block gives; that its instant is the anchored
    # manifest's and its block the chain's is held by whoever supplies the evidence
    # (listening_evidence.manifest_binding_problems, verify_draw_on_chain)
    if plan.draw is not None and listed != list(rounds.items_heard(every, plan.draw)):
        raise CompetitionEconomicResultError(
            "the listening plan's items are not the competition's items its draw's block gives"
        )

    contenders = {
        subject.hotkey: (aggregate, subject)
        for aggregate, subject in zip(aggregates, competition.subjects, strict=True)
        if subject.role == "contender"
    }
    items = len(competition.items)
    used: set[str] = set()
    for candidate in plan.candidates:
        if not (
            len(candidate.packet_digests)
            == len(candidate.audit_bundle_digests)
            == len(candidate.output_digests)
            == items
        ):
            raise CompetitionEconomicResultError(
                f"listening candidate {candidate.hotkey!r} does not name one packet, bundle "
                "and output per item"
            )
        known = contenders.get(candidate.hotkey)
        if known is not None:
            aggregate, subject = known
            if (
                tuple(candidate.packet_digests) != tuple(subject.packet_digests)
                or tuple(candidate.audit_bundle_digests) != tuple(subject.audit_bundle_digests)
                or candidate.run_seconds != subject.run_seconds
                or candidate.repo_account != repo_account_key(subject.repo_url)
                or candidate.tree_sha != subject.tree_sha
            ):
                raise CompetitionEconomicResultError(
                    f"listening candidate {candidate.hotkey!r} names other packets, bundles, a "
                    "run time, a repository or a source tree than its subject"
                )
            score = aggregate.score
        else:
            try:
                values = [
                    _validated_score(digest, evidence.candidate_packet_scores[digest])
                    for digest in candidate.packet_digests
                ]
            except KeyError as exc:
                raise CompetitionEconomicResultError(
                    f"the packets of listening candidate {candidate.hotkey!r} are missing: {exc}"
                ) from exc
            used.update(candidate.packet_digests)
            score = economic_score(values, candidate.run_seconds, rules, what=candidate.hotkey)[0]
        if candidate.score != score:
            raise CompetitionEconomicResultError(
                f"listening candidate {candidate.hotkey!r} states a score its packets do not give"
            )
    unused = sorted(set(evidence.candidate_packet_scores) - used)
    if unused:
        raise CompetitionEconomicResultError(f"packet scores of no gone candidate were supplied: {unused}")
    missing = sorted(set(contenders) - {candidate.hotkey for candidate in plan.candidates})
    if missing:
        raise CompetitionEconomicResultError(
            f"contender(s) of the result are no candidates of the listening plan: {missing}"
        )
    chosen = rounds.select_finalists(
        plan.candidates,
        count=committed.finalists,
        podium_min_score=None if rules is None else rules.podium_min_score,
    )
    if tuple(chosen) != tuple(plan.finalists):
        raise CompetitionEconomicResultError(
            "the listening plan's finalists are not the ones its candidates give"
        )
    if votes is not None:
        problems = rounds.votes_problems(plan, votes)
        if problems:
            raise CompetitionEconomicResultError(
                "the listening votes do not fit the plan: " + "; ".join(problems[:4])
            )
    outcome, places = listening_outcome(competition, plan, votes, min_listeners=committed.min_listeners)
    if outcome != committed.outcome:
        raise CompetitionEconomicResultError(
            f"the listening round's outcome is {outcome!r}, the input states {committed.outcome!r}"
        )
    return places


def unproven_identities(competition: CompetitionInput, plan: object) -> list[str]:
    """Candidates the plan lists as not registered, or under another uid, that are
    registered contenders of the result at the close. Nothing published shows who was
    registered at the plan's census block, so such a claim cannot be held to anything,
    and it is exactly what a plan's maker would write to keep an entry out of the
    finalists."""
    subjects = {
        subject.hotkey: subject for subject in competition.subjects if subject.role == "contender"
    }
    return sorted(
        candidate.hotkey
        for candidate in plan.candidates
        if candidate.hotkey in subjects
        and (candidate.coldkey is None or candidate.uid != subjects[candidate.hotkey].uid)
    )


def listening_outcome(
    competition: CompetitionInput, plan: object, votes: object | None, *, min_listeners: int
) -> tuple[str, dict[str, int]]:
    """(the round's outcome, the places it gives) for a competition input and its plan
    and votes. ``identities_unproven`` (no places) when a registered contender of the
    result is listed in the plan as unregistered or under another uid
    (:func:`unproven_identities`): the round is void and the automatic order stands.
    Otherwise the podium's outcome, and places only when the listeners decided."""
    from vidaio.competition import listening as rounds

    if unproven_identities(competition, plan):
        return "identities_unproven", {}
    present = {
        subject.hotkey
        for subject in competition.subjects
        if subject.role == "contender" and not subject.dedup_excluded
    }
    try:
        decided, places = rounds.listening_places(
            plan, votes, min_listeners=min_listeners, present=present
        )
    except rounds.ListeningError as exc:
        raise CompetitionEconomicResultError(f"the listening round cannot be decided: {exc}") from exc
    return decided.outcome, places


def _v14_result_provenance(
    competition: CompetitionInput,
) -> tuple[datetime, int, str]:
    """Read the v14 fields while epoch/log.py is updated by its owning agent.

    This deliberately fails clearly against an older CompetitionInput instead of
    falling back to its database completion timestamp.
    """
    missing = [
        name
        for name in ("applied_at", "baseline_version", "baseline_artifact_digest")
        if not hasattr(competition, name)
    ]
    if missing:
        raise CompetitionEconomicResultError(
            "schema-v14 CompetitionInput lacks required economic provenance: "
            + ", ".join(missing)
        )
    return (
        getattr(competition, "applied_at"),
        getattr(competition, "baseline_version"),
        getattr(competition, "baseline_artifact_digest"),
    )


def _competition_rules(competition: CompetitionInput) -> CompetitionRules | None:
    committed = getattr(competition, "rules", None)
    if committed is None:
        return None
    try:
        return CompetitionRules(
            crown_margin=committed.crown_margin,
            crown_min_score=committed.crown_min_score,
            podium_min_margin=committed.podium_min_margin,
            podium_min_score=committed.podium_min_score,
            # the anchored payout policy (tokenomics v3) travels with the rules
            crown_competition_share=getattr(committed, "crown_competition_share", None),
            podium_competition_share=getattr(committed, "podium_competition_share", None),
            crown_split=getattr(committed, "crown_split", None),
            podium_split=getattr(committed, "podium_split", None),
            redistribute_empty_places=getattr(committed, "redistribute_empty_places", None),
            no_qualifier_closes_window=getattr(committed, "no_qualifier_closes_window", None),
        )
    except ValueError as exc:
        raise CompetitionEconomicResultError(
            f"committed competition rules are invalid: {exc}"
        ) from exc


def derive_competition_economics(
    competition: CompetitionInput,
    packet_scores: Mapping[str, float],
    listening: ListeningEvidence | None = None,
) -> CompetitionEconomicDerivation:
    """Derive the unique ranked ``CompetitionResult`` from recomputed packet scores and,
    on a competition with a listening round, from its published plan and votes."""
    aggregates = aggregate_subject_scores(competition, packet_scores)
    has_baseline = getattr(competition, "baseline_version", None) is not None
    baseline = _single_role(aggregates, "baseline", required=has_baseline)
    if has_baseline and baseline is None:  # narrowed by required=True above
        raise CompetitionEconomicResultError("competition has no archived baseline")
    if not has_baseline and baseline is not None:
        raise CompetitionEconomicResultError(
            "a competition committed without a baseline carries a baseline subject"
        )
    unsupported = sorted(
        subject.subject_id
        for subject in aggregates
        if subject.role not in {"baseline", "contender"}
    )
    if unsupported:
        raise CompetitionEconomicResultError(
            "schema-v14 economic subjects may only be baseline or contender; "
            f"unsupported={unsupported}"
        )

    dedup_excluded_subjects = {
        subject.subject_id
        for subject in competition.subjects
        if subject.role == "contender" and subject.dedup_excluded
    }
    places = _listening_places(competition, aggregates, listening)
    contenders = [
        _contender_result(subject, places.get(subject.hotkey or ""))
        for subject in aggregates
        if subject.role == "contender"
        and subject.subject_id not in dedup_excluded_subjects
    ]
    if not contenders:
        raise CompetitionEconomicResultError(
            "an economic competition requires at least one contender"
        )
    # Every committed, non-deduplicated contender stays in the result (the epoch log
    # binds the result to exactly that identity set). The anchored podium conditions
    # select the PAID ranks later, in the reward-window fold.
    rules = _competition_rules(competition)
    decision = 0.0 if baseline is None else baseline.score
    for contender in contenders:
        # A placed finalist cleared the floor to be one (the same decimal comparison):
        # so the contenders that qualify for a paid place are still a prefix of the
        # result's order, which the reward-window fold relies on.
        if contender.listening_place is not None and not qualifies_for_podium(
            rules, decision, contender.score
        ):
            raise CompetitionEconomicResultError(
                f"listening finalist {contender.hotkey!r} does not qualify for a paid place"
            )
    contenders.sort(key=result_order_key)
    applied_at, baseline_version, baseline_artifact_digest = _v14_result_provenance(
        competition
    )
    result = CompetitionResult(
        competition_id=competition.competition_id,
        track=competition.track,
        cycle=competition.cycle,
        applied_at=applied_at,
        contenders=tuple(contenders),
        baseline_score=None if baseline is None else baseline.score,
        baseline_version=baseline_version,
        baseline_artifact_digest=baseline_artifact_digest,
        rules=rules,
    )
    return CompetitionEconomicDerivation(
        result=result,
        subject_aggregates=aggregates,
        baseline_score=None if baseline is None else baseline.score,
    )


def derive_competition_result(
    competition: CompetitionInput,
    packet_scores: Mapping[str, float],
    listening: ListeningEvidence | None = None,
) -> CompetitionResult:
    """Convenience view returning only the tokenomics result."""
    return derive_competition_economics(competition, packet_scores, listening).result
