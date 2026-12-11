"""The orchestrator's side of a dubbing competition's listening round.

Only a competition whose manifest carries ``dubbing.listening`` has any of this; for
every other competition each function here returns at once and writes nothing.

1. **Listeners** (:func:`register_listeners`, control API). The operator names the
   listeners (pseudonyms, at least ``min_listeners``) at any time before the plan is
   built; the latest registration counts, and none is taken once the plan exists.
2. **The plan** (:func:`build_plan`, the ``AWAITING_END_TIME`` stage). Once scoring has
   closed and the listeners are named (and, for a round that draws its items, once its
   draw block is finalized: :func:`read_draw_block`), the orchestrator takes the
   candidates (every machine-accepted entry with its automatic final score, computed by
   the one function the result uses, its packets, and its uid and coldkey at a
   finalized chain block), chooses the finalists
   (:func:`~vidaio.competition.listening.select_finalists`), takes the items heard
   (every item, or the draw: :func:`~vidaio.competition.listening.draw_items`),
   renders every finalist's mix for every item heard with the one recipe
   (:func:`~vidaio.scoring_worker.dubbing_mixdown.render_mix`) and writes the round's
   folder: ``plan.json``, the mixes with their records, the items' pictures and the
   label secret (mode 0600). Event ``listening_plan_built`` names the plan by digest.
   Nothing of it is public until the result. A run that fails for this machine's
   reasons is retried at the next tick; a round with no plan by its deadline places
   nobody (the automatic order stands).
3. **The votes** (:func:`register_votes`, control API): the canonical votes file the
   operator's ``listening-votes`` command writes, taken once, before the deadline,
   only if it fits the plan. Event ``listening_votes_registered``.
4. **The field is fixed once the plan exists**: an operator's ``reject`` is refused
   from then on (:func:`reject_refusal`), so nobody can be taken out once the votes may
   be known.
5. **Publication** (:func:`public_files`): the plan, the votes, every mix and every
   record, uploaded with the hidden inputs and the outputs when the competition is due.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from vidaio.audit.store import ArtifactKind
from vidaio.competition import repository as repo
from vidaio.competition.listening import (
    LISTENER_PATTERN,
    MIN_LISTENERS_FLOOR,
    Finalist,
    ListeningError,
    ListeningPlan,
    PlanDraw,
    PlanItem,
    PlanMix,
    automatic_order,
    items_heard,
    label_commitment,
    load_plan,
    load_votes,
    select_finalists,
    votes_problems,
)
from vidaio.competition.listening_round import (
    EVENT_LISTENING_LISTENERS,
    EVENT_LISTENING_PLAN_BUILT,
    EVENT_LISTENING_PLAN_STARTED,
    EVENT_LISTENING_VOTES_REGISTERED,
    PLAN_FILE,
    VOTES_FILE,
    draw_at,
    listening_block,
    listening_deadline,
    listening_event,
    plan_folder,
    scoring_closed_at,
)
from vidaio.competition.states import TERMINAL_PHASES, Phase

__all__ = [
    "LABEL_SECRET_FILE",
    "PlanJob",
    "build_plan",
    "listening_candidates",
    "prepare_plan",
    "read_draw_block",
    "read_identities",
    "record_plan",
    "render_plan",
    "require_committed_decoder",
    "public_files",
    "register_listeners",
    "register_votes",
    "reject_refusal",
    "round_status",
]

LABEL_SECRET_FILE = "label-secret"
_HOTKEY_FOLDER = re.compile(r"[A-Za-z0-9_-]{1,128}")


class ListeningStageError(ValueError):
    """A request about a listening round that cannot be granted (an operator's call)."""


def _manifest_block(conn: sqlite3.Connection, competition_id: str) -> tuple[Any, Any]:
    comp = repo.get_competition(conn, competition_id)
    if comp is None:
        raise KeyError(f"unknown competition {competition_id}")
    manifest = repo.get_manifest(conn, competition_id)
    return manifest, listening_block(manifest)


# --- listeners --------------------------------------------------------------------------


def register_listeners(
    conn: sqlite3.Connection,
    competition_id: str,
    listeners: list[str],
    *,
    operator: str,
    now: datetime,
) -> list[str]:
    """Name the round's listeners (pseudonyms). Allowed until the plan is built."""
    manifest, block = _manifest_block(conn, competition_id)
    if block is None:
        raise ListeningStageError(f"{competition_id} has no listening round")
    comp = repo.get_competition(conn, competition_id)
    assert comp is not None
    if comp.status in TERMINAL_PHASES:
        raise ListeningStageError(f"{competition_id} is {comp.status.value}")
    if (
        listening_event(conn, competition_id, EVENT_LISTENING_PLAN_STARTED) is not None
        or listening_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT) is not None
    ):
        raise ListeningStageError("the plan is being made or built: its listeners are fixed")
    names = sorted(listeners)
    if len(set(names)) != len(names) or any(
        re.fullmatch(LISTENER_PATTERN, name) is None for name in names
    ):
        raise ListeningStageError("listeners are distinct pseudonyms of letters, digits, - and _")
    if len(names) < max(block.min_listeners, MIN_LISTENERS_FLOOR):
        raise ListeningStageError(
            f"{len(names)} listeners named, the round needs at least {block.min_listeners}"
        )
    if not operator.strip():
        raise ListeningStageError("the operator is named")
    repo.record_event(
        conn,
        competition_id,
        EVENT_LISTENING_LISTENERS,
        now,
        payload={"listeners": names, "operator": operator.strip()},
    )
    return names


# --- the plan ---------------------------------------------------------------------------


def listening_candidates(
    conn: sqlite3.Connection,
    competition_id: str,
    manifest: Any,
    identities: dict[str, tuple[int, str]],
    store: Any = None,
) -> list[Finalist]:
    """Every machine-accepted entry with its automatic final score (the one definition
    the result uses), its packets, audit bundles and outputs in item order, the
    repository account and source tree it was enrolled from, and, when registered
    (``identities``: hotkey -> (uid, coldkey)), its uid and coldkey. ``store`` reads a
    bundle for a row whose output the database does not name."""
    from vidaio.audit.bundle import AuditBundle
    from vidaio.audit.store import ArtifactKind as Kind
    from vidaio.competition.economic_result import economic_score, repo_account_key
    from vidaio.competition.epoch_evidence import (
        _effective_batch_timeout,
        _performance_rows,
        _subject_run_seconds,
    )
    from vidaio.competition.orchestrator import persistence as pers
    from vidaio.epoch.log import CompetitionRulesInput

    rules = (
        None
        if manifest.result_rules is None
        else CompetitionRulesInput(**manifest.result_rules.model_dump())
    )
    timed = rules is not None and rules.has_speed_term
    items = [int(row["item_id"]) for row in pers.list_items(conn, competition_id)]
    candidates: list[Finalist] = []
    for record in repo.list_contenders(conn, competition_id):
        if record.is_calibration or record.status != "BUILT" or not record.hotkey:
            continue
        rows = _performance_rows(conn, competition_id, record.contender_id)
        if [int(row["item_id"]) for row in rows] != items:
            raise ListeningStageError(
                f"contender {record.contender_id} has no score on every item"
            )
        run_seconds = None
        if timed:
            run_seconds = _subject_run_seconds(
                conn,
                competition_id,
                record.contender_id,
                batch_timeout_seconds=_effective_batch_timeout(
                    conn, competition_id, manifest.sandbox_resources.batch_timeout_seconds
                ),
                subject_id=f"contender:{record.contender_id}",
            )
        score = economic_score(
            [float(row["item_score"]) for row in rows], run_seconds, rules, what=record.hotkey
        )[0]
        uid, coldkey = identities.get(record.hotkey, (None, None))
        outputs = []
        for row in rows:
            if row["audit_bundle_digest"] is None:
                raise ListeningStageError(
                    f"contender {record.contender_id} has a score without its audit bundle"
                )
            if row["output_sha256"] is not None:
                outputs.append(str(row["output_sha256"]))
                continue
            if store is None:
                raise ListeningStageError("an output is named only by its bundle and no store was given")
            bundle = AuditBundle.model_validate_json(
                store.get_digest_limited(
                    Kind.AUDIT_BUNDLE, str(row["audit_bundle_digest"]), max_bytes=4 * 1024 * 1024
                )
            )
            outputs.append(bundle.miner_output.digest)
        candidates.append(
            Finalist(
                hotkey=record.hotkey,
                uid=uid,
                coldkey=coldkey,
                score=score,
                packet_digests=tuple(str(row["score_packet_digest"]) for row in rows),
                run_seconds=run_seconds,
                audit_bundle_digests=tuple(str(row["audit_bundle_digest"]) for row in rows),
                output_digests=tuple(outputs),
                repo_account=repo_account_key(record.repo_url),
                tree_sha=record.tree_sha or None,
            )
        )
    return candidates


@dataclass(frozen=True)
class PlanJob:
    """Everything a plan is made from, read from the database; rendering it touches
    files only (:func:`render_plan`), so it can run away from the event loop."""

    competition_id: str
    manifest_sha256: str
    aspects: tuple[str, ...]
    keep_original_nonverbal: bool
    finalists: tuple[Finalist, ...]
    candidates: tuple[Finalist, ...]
    census_block: int | None
    listeners: tuple[str, ...]
    #: per item heard: (index, commitment, language, scoring bundle, served bundle)
    items: tuple[tuple[int, str, str, Path, Path], ...]
    #: (hotkey, item index) -> the entry's output file, or None (no track)
    outputs: dict[tuple[str, int], Path | None]
    folder: Path
    #: the draw, for a round that hears some items per language
    draw: PlanDraw | None = None
    #: when scoring closed (recorded with a drawn plan: after the draw's instant, the
    #: draw was known while the last scores were made)
    scoring_closed_at: datetime | None = None


def prepare_plan(
    conn: sqlite3.Connection,
    competition_id: str,
    *,
    identities: dict[str, tuple[int, str]],
    census_block: int | None,
    inputs_dir: Path,
    outputs_dir: Path,
    work_dir: Path,
    now: datetime,
    store: Any = None,
    draw_block: tuple[int, str] | None = None,
) -> PlanJob | None:
    """The plan to build if it is due: the competition is in ``AWAITING_END_TIME``,
    has a listening round, no plan yet, its listeners are named and the deadline has
    not passed, and for a round that draws its items its draw block is given (else
    ``None``). ``identities`` (hotkey -> (uid, coldkey)) are the registrations at
    ``census_block``; ``draw_block`` is (block, hash) from :func:`read_draw_block`.

    It records ``listening_plan_started`` first (once): from then on an operator's
    reject is refused, so nobody can be taken out of a plan being rendered."""
    manifest, block = _manifest_block(conn, competition_id)
    comp = repo.get_competition(conn, competition_id)
    if block is None or comp is None or comp.status is not Phase.AWAITING_END_TIME:
        return None
    if listening_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT) is not None:
        return None
    deadline = listening_deadline(conn, competition_id, manifest)
    if deadline is None or now >= deadline:
        return None
    named = listening_event(conn, competition_id, EVENT_LISTENING_LISTENERS)
    if named is None:
        return None
    draw = None
    at = draw_at(manifest)
    if at is not None:
        if draw_block is None:
            return None  # the draw block is not finalized yet
        draw = PlanDraw(
            items_per_language=block.items_per_language, at=at,
            block=draw_block[0], block_hash=draw_block[1],
        )  # fmt: skip
    from vidaio.competition.orchestrator import persistence as pers

    if listening_event(conn, competition_id, EVENT_LISTENING_PLAN_STARTED) is None:
        repo.record_event(
            conn, competition_id, EVENT_LISTENING_PLAN_STARTED, now, payload={"census_block": census_block}
        )
    candidates = listening_candidates(conn, competition_id, manifest, identities, store)
    rules = manifest.result_rules
    finalists = select_finalists(
        candidates,
        count=block.finalists,
        podium_min_score=None if rules is None else rules.podium_min_score,
    )
    for finalist in finalists:
        if _HOTKEY_FOLDER.fullmatch(finalist.hotkey) is None:
            raise ListeningStageError(f"{finalist.hotkey!r} cannot name a folder")
    contender_of = {
        record.hotkey: record.contender_id
        for record in repo.list_contenders(conn, competition_id)
        if not record.is_calibration
    }
    rows = pers.list_items(conn, competition_id)
    every = [
        (
            int(item["item_index"]),
            str(manifest.evaluation_item_commitments[int(item["item_index"])]),
            manifest.dubbing.languages[int(item["item_index"])],
        )
        for item in rows
    ]
    heard = {index for index, _commitment, _language in items_heard(every, draw)}
    items = []
    outputs: dict[tuple[str, int], Path | None] = {}
    for item in rows:
        index = int(item["item_index"])
        if index not in heard:
            continue
        items.append(
            (
                index,
                str(manifest.evaluation_item_commitments[index]),
                manifest.dubbing.languages[index],
                inputs_dir / str(item["reference_sha256"]),
                inputs_dir / str(item["input_sha256"]),
            )
        )
        for finalist in finalists:
            row = conn.execute(
                "SELECT output_sha256, output_bytes FROM performance_history"
                " WHERE competition_id = ? AND contender_id = ? AND item_id = ?",
                (competition_id, contender_of[finalist.hotkey], int(item["item_id"])),
            ).fetchone()
            output = None
            if row is not None and row["output_sha256"] and int(row["output_bytes"] or 0) > 0:
                output = outputs_dir / str(row["output_sha256"])
            outputs[(finalist.hotkey, index)] = output
    return PlanJob(
        competition_id=competition_id,
        manifest_sha256=manifest.manifest_digest(),
        aspects=tuple(block.aspects),
        keep_original_nonverbal=bool(manifest.dubbing.keep_original_nonverbal),
        finalists=tuple(finalists),
        candidates=automatic_order(candidates),
        census_block=census_block,
        listeners=tuple(named["listeners"]),
        items=tuple(items),
        outputs=outputs,
        folder=plan_folder(work_dir, competition_id),
        draw=draw,
        scoring_closed_at=None if draw is None else scoring_closed_at(conn, competition_id),
    )


def render_plan(job: PlanJob, decoder: Any) -> dict[str, Any]:
    """Render every finalist's mix for every item and write the round's folder (built
    aside and moved into place whole). Returns the event payload. A failure of this
    machine raises; a track an entry returned that cannot be mixed is written into the
    plan as that entry's."""
    from vidaio.scoring_worker.dubbing_mixdown import EntryTrackError, render_mix

    folder = job.folder
    building = folder.with_name(folder.name + ".building")
    if folder.is_symlink():
        raise ListeningStageError(f"{folder} is a link")
    # a folder left by a run that was never recorded (the process stopped between the
    # move and the event) is nobody's plan: it is made again, with a new secret
    shutil.rmtree(folder, ignore_errors=True)
    shutil.rmtree(building, ignore_errors=True)
    (building / "mixes").mkdir(parents=True)
    (building / "pictures").mkdir()
    mixes: list[PlanMix] = []
    for index, _commitment, _language, scoring, served in job.items:
        picture = building / "pictures" / f"item-{index:03d}.mp4"
        for finalist in job.finalists:
            output = job.outputs[(finalist.hotkey, index)]
            dest = building / "mixes" / finalist.hotkey / f"item-{index:03d}.wav"
            dest.parent.mkdir(exist_ok=True)
            if output is None or output.is_symlink() or not output.is_file():
                mixes.append(
                    PlanMix(
                        hotkey=finalist.hotkey,
                        item_index=index,
                        problem="the entry returned no track for this item",
                    )
                )
                continue
            with tempfile.TemporaryDirectory(prefix="vidaio-listening-mix-") as work:
                try:
                    render_mix(
                        decoder=decoder,
                        scoring_bundle=scoring,
                        entry_output=output,
                        dest=dest,
                        keep_original_nonverbal=job.keep_original_nonverbal,
                        work_dir=work,
                        served_bundle=served,
                        picture_dest=None if picture.exists() else picture,
                    )
                except EntryTrackError as exc:
                    mixes.append(
                        PlanMix(hotkey=finalist.hotkey, item_index=index, problem=str(exc)[:400])
                    )
                    continue
            mixes.append(
                PlanMix(
                    hotkey=finalist.hotkey,
                    item_index=index,
                    mix_sha256=_sha256_file(dest),
                    record_sha256=_sha256_file(Path(f"{dest}.json")),
                )
            )
    secret = secrets.token_hex(32)
    plan = ListeningPlan(
        competition_id=job.competition_id,
        manifest_sha256=job.manifest_sha256,
        aspects=job.aspects,
        finalists=job.finalists,
        candidates=job.candidates,
        census_block=job.census_block,
        items=[
            PlanItem(item_index=index, item_commitment=commitment, language=language)
            for index, commitment, language, _scoring, _served in job.items
        ],
        draw=job.draw,
        mixes=mixes,
        listeners=job.listeners,
        label_commitment=label_commitment(secret),
    )
    data = plan.canonical_bytes()
    (building / PLAN_FILE).write_bytes(data)
    handle = os.open(building / LABEL_SECRET_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w") as out:
        out.write(secret + "\n")
    os.replace(building, folder)
    payload = {
        "plan_sha256": hashlib.sha256(data).hexdigest(),
        "plan_bytes": len(data),
        "finalists": [f.hotkey for f in job.finalists],
        "listeners": list(job.listeners),
        "census_block": job.census_block,
        "mixes": sum(1 for mix in mixes if mix.heard),
    }
    if job.draw is not None:
        closed = job.scoring_closed_at
        payload["draw_block"] = job.draw.block
        payload["items"] = [index for index, *_rest in job.items]
        # whether the draw was known while the last scores were made: the schedule's
        # promise (competition.listening_draw_min_scoring_hours), made visible
        payload["scoring_closed_at"] = None if closed is None else closed.isoformat()
        payload["scoring_closed_after_draw"] = closed is not None and closed > job.draw.at
    return payload


def record_plan(
    conn: sqlite3.Connection, competition_id: str, payload: dict[str, Any], now: datetime
) -> bool:
    """Record the built plan (once), unless the round's deadline has passed while it
    was rendered (``now``: when rendering ended): then nothing is recorded, ``False``
    is returned, and the round has no plan (the automatic order stands)."""
    if listening_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT) is not None:
        raise ListeningStageError("a plan is already recorded")
    deadline = listening_deadline(conn, competition_id, repo.get_manifest(conn, competition_id))
    if deadline is None or now >= deadline:
        return False
    repo.record_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT, now, payload=payload)
    return True


def require_committed_decoder(scoring_client: Any, decoder: Any, measure_runtime: str | None) -> None:
    """Refuse to render a round's mixes with another ffmpeg than the one the
    competition's measurement runtime commits to: the scoring worker states its runtime
    (``dubbing_runtime``: the digest and what it is the digest of, the decoder
    included); the digest has to be the manifest's and the decoder's own identity the
    one named there."""
    ask = getattr(scoring_client, "dubbing_runtime", None)
    if not callable(ask):
        raise ListeningStageError(
            "the scoring client cannot state the measurement runtime the decoder is held to"
        )
    stated = ask()
    if not isinstance(stated, dict) or stated.get("digest") != measure_runtime:
        raise ListeningStageError(
            "the scoring worker's measurement runtime is not the competition's"
        )
    committed = (stated.get("attestation") or {}).get("decoder")
    if decoder.identity() != committed:
        raise ListeningStageError(
            "orchestrator.listening_ffmpeg_path is not the ffmpeg the competition's "
            "measurement runtime commits to"
        )


def read_draw_block(chain: Any, at: datetime) -> tuple[int, str] | None:
    """(block, hash) of a round's draw block: the first finalized block whose timestamp
    is at or after ``at`` (:func:`~vidaio.competition.listening_round.draw_at`), or
    ``None`` while the finalized head has not reached ``at``. The block is fixed by
    ``at`` and the chain alone, not by when this is called: a later call finds the same
    block (``listening_evidence.verify_draw_on_chain`` holds a plan to it).

    The search steps back from the finalized head and halves the gap, so the chain has
    to serve the time of blocks back to the draw block (an archive node, when the plan
    is built long after ``at``)."""
    if chain is None:
        raise ListeningStageError("a round's draw needs the chain")
    readers = {
        name: getattr(chain, name, None) for name in ("finalized_block", "block_time", "block_hash")
    }
    missing = sorted(name for name, reader in readers.items() if not callable(reader))
    if missing:
        raise ListeningStageError("a round's draw needs the chain adapter's " + ", ".join(missing))

    def time_of(number: int) -> datetime:
        value = readers["block_time"](number)
        if value is None:
            raise ListeningStageError(f"block {number} has no readable time")
        return value

    head = int(readers["finalized_block"]())
    head_time = time_of(head)
    if head_time < at:
        return None
    # a block before the instant, stepping back from the head (about 12 s a block)
    high, low = head, None
    step = max(1, int((head_time - at).total_seconds() // 12) + 1)
    while high > 0:
        candidate = max(0, high - step)
        if time_of(candidate) < at:
            low = candidate
            break
        high, step = candidate, step * 2
    if low is not None:
        while high - low > 1:
            middle = (low + high) // 2
            if time_of(middle) < at:
                low = middle
            else:
                high = middle
    digest = readers["block_hash"](high)
    normalized = None if digest is None else str(digest).lower().removeprefix("0x")
    if normalized is None or re.fullmatch(r"[0-9a-f]{64}", normalized) is None:
        raise ListeningStageError(f"the draw block {high} has no readable hash")
    return high, normalized


def read_identities(chain: Any) -> tuple[dict[str, tuple[int, str]], int | None]:
    """hotkey -> (uid, coldkey) at a finalized block, and that block (``None`` when the
    adapter cannot name one). Pinned to the block when the adapter can read one."""
    if chain is None:
        raise ListeningStageError("the finalists' identities need the chain")
    block = None
    finalized = getattr(chain, "finalized_block", None)
    pinned = getattr(chain, "neurons_at", None)
    if callable(finalized):
        block = int(finalized())
    if block is not None and callable(pinned):
        neurons = pinned(block)
    else:
        refresh = getattr(chain, "refresh", None)
        if callable(refresh):
            refresh()
        neurons = chain.neurons()
        block = None
    return {n.hotkey: (int(n.uid), str(n.coldkey)) for n in neurons}, block


def build_plan(
    conn: sqlite3.Connection,
    competition_id: str,
    *,
    chain: Any,
    inputs_dir: Path,
    outputs_dir: Path,
    work_dir: Path,
    decoder_factory: Callable[[], Any],
    now: datetime,
    store: Any = None,
    rendered_at: datetime | None = None,
) -> dict[str, Any] | None:
    """:func:`prepare_plan`, :func:`render_plan` and :func:`record_plan` in one call
    (the service runs the middle part off its event loop). ``rendered_at`` stands for
    the clock when rendering ends (``now`` when not given)."""
    manifest, block = _manifest_block(conn, competition_id)
    if block is None or listening_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT) is not None:
        return None
    at = draw_at(manifest)
    if at is not None and now < at:
        return None  # no block can be the draw's yet: the chain is not read
    draw_block = None if at is None else read_draw_block(chain, at)
    if at is not None and draw_block is None:
        return None  # the draw block is not finalized yet
    identities, census_block = read_identities(chain)
    job = prepare_plan(
        conn,
        competition_id,
        identities=identities,
        census_block=census_block,
        inputs_dir=inputs_dir,
        outputs_dir=outputs_dir,
        work_dir=work_dir,
        now=now,
        store=store,
        draw_block=draw_block,
    )
    if job is None:
        return None
    payload = render_plan(job, decoder_factory())
    if not record_plan(conn, competition_id, payload, rendered_at or now):
        return None
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _plan(conn: sqlite3.Connection, competition_id: str, work_dir: Path) -> tuple[ListeningPlan, Path, dict]:
    event = listening_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT)
    if event is None:
        raise ListeningStageError("no plan has been built for this round")
    folder = plan_folder(work_dir, competition_id)
    data = (folder / PLAN_FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != event["plan_sha256"]:
        raise ListeningStageError("the round's plan on disk is not the recorded one")
    return load_plan(data), folder, event


# --- the votes --------------------------------------------------------------------------


def register_votes(
    conn: sqlite3.Connection,
    competition_id: str,
    votes_bytes: bytes,
    *,
    operator: str,
    work_dir: Path,
    now: datetime,
) -> dict[str, Any]:
    """Take the round's one votes file: in ``AWAITING_END_TIME``, after the plan and
    before the deadline, once, only when it fits the plan."""
    manifest, block = _manifest_block(conn, competition_id)
    if block is None:
        raise ListeningStageError(f"{competition_id} has no listening round")
    comp = repo.get_competition(conn, competition_id)
    assert comp is not None
    if comp.status is not Phase.AWAITING_END_TIME:
        raise ListeningStageError(f"votes are taken in AWAITING_END_TIME; {competition_id} is {comp.status.value}")
    deadline = listening_deadline(conn, competition_id, manifest)
    if deadline is None or now >= deadline:
        raise ListeningStageError("the round's deadline has passed")
    if listening_event(conn, competition_id, EVENT_LISTENING_VOTES_REGISTERED) is not None:
        raise ListeningStageError("a votes file is registered once and never corrected")
    if not operator.strip():
        raise ListeningStageError("the operator is named")
    plan, folder, _event = _plan(conn, competition_id, work_dir)
    try:
        votes = load_votes(votes_bytes)
    except ListeningError as exc:
        raise ListeningStageError(str(exc)) from exc
    problems = votes_problems(plan, votes)
    if problems:
        raise ListeningStageError("the votes do not fit the plan: " + "; ".join(problems[:6]))
    # written aside, recorded, then moved into place: a registration that failed half
    # way (the event not recorded) can be made again, and a file already in place from
    # such an attempt is taken when it holds the very same bytes
    target = folder / VOTES_FILE
    if target.is_symlink() or (target.exists() and target.read_bytes() != votes_bytes):
        raise ListeningStageError(f"{target} holds other votes than these")
    aside = folder / (VOTES_FILE + ".registering")
    aside.unlink(missing_ok=True)
    handle = os.open(aside, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    with os.fdopen(handle, "wb") as out:
        out.write(votes_bytes)
    payload = {
        "votes_sha256": hashlib.sha256(votes_bytes).hexdigest(),
        "votes_bytes": len(votes_bytes),
        "listeners": list(votes.listeners),
        "ballots": len(votes.ballots),
        "operator": operator.strip(),
    }
    repo.record_event(conn, competition_id, EVENT_LISTENING_VOTES_REGISTERED, now, payload=payload)
    os.replace(aside, target)
    return payload


# --- what else the round changes ----------------------------------------------------------


def reject_refusal(conn: sqlite3.Connection, competition_id: str) -> str | None:
    """Why an operator may not reject a contender now, or ``None``. Once the plan of a
    listening round is being made its field is fixed: a reject while it is rendered
    would leave a rejected finalist in the plan, and one after the votes might be known
    would let somebody remove a finalist the listeners prefer."""
    if (
        listening_event(conn, competition_id, EVENT_LISTENING_PLAN_STARTED) is not None
        or listening_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT) is not None
    ):
        return "the listening round's plan is being made or built: its field is fixed"
    return None


def round_status(
    conn: sqlite3.Connection, competition_id: str, manifest: Any, work_dir: Path | None = None
) -> dict[str, Any] | None:
    """The round's state for the status page, or ``None`` without a round. With the
    round's folder (``work_dir``) and registered votes, ``paid_order`` is the
    listeners' order among the finalists (``None`` while undecided or void)."""
    block = listening_block(manifest)
    if block is None:
        return None
    paid_order = None
    if work_dir is not None and listening_event(conn, competition_id, EVENT_LISTENING_VOTES_REGISTERED):
        from vidaio.competition.listening import listening_places

        try:
            plan, folder, _event = _plan(conn, competition_id, work_dir)
            votes = load_votes((folder / VOTES_FILE).read_bytes())
            _outcome, places = listening_places(
                plan, votes, min_listeners=block.min_listeners,
                present={f.hotkey for f in plan.finalists},
            )  # fmt: skip
            paid_order = sorted(places, key=places.get) or None
        except (OSError, ListeningError, ListeningStageError):
            paid_order = None
    deadline = listening_deadline(conn, competition_id, manifest)
    plan = listening_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT)
    votes = listening_event(conn, competition_id, EVENT_LISTENING_VOTES_REGISTERED)
    named = listening_event(conn, competition_id, EVENT_LISTENING_LISTENERS)
    at = draw_at(manifest)
    draw = None
    if at is not None:
        # a round that draws its items: the instant, and once the plan is built its
        # block and whether scoring closed after the instant
        draw = {
            "at": at.isoformat(),
            "items_per_language": block.items_per_language,
            "block": None if plan is None else plan.get("draw_block"),
            "scoring_closed_after_draw": None if plan is None else plan.get("scoring_closed_after_draw"),
        }
    return {
        "deadline": None if deadline is None else deadline.isoformat(),
        "listeners": None if named is None else named["listeners"],
        "plan_sha256": None if plan is None else plan["plan_sha256"],
        "finalists": None if plan is None else plan["finalists"],
        "votes_sha256": None if votes is None else votes["votes_sha256"],
        "note": (
            "the status's podium is the automatic order; the paid order among the finalists "
            "is the listeners' (paid_order, when the round is decided), and the epoch result "
            "applies the close-block census and the deduplication on top"
        ),
        "paid_order": paid_order,
        **({} if draw is None else {"draw": draw}),
    }


def public_files(
    conn: sqlite3.Connection, competition_id: str, work_dir: Path
) -> list[tuple[ArtifactKind, str, int, Path]]:
    """Every file of the round that is published with the result: the plan, the votes,
    each mix (as an output) and each mix's record. Empty without a plan."""
    if listening_event(conn, competition_id, EVENT_LISTENING_PLAN_BUILT) is None:
        return []
    plan, folder, _event = _plan(conn, competition_id, work_dir)
    files: list[tuple[ArtifactKind, str, int, Path]] = []

    def add(kind: ArtifactKind, path: Path, digest: str | None = None) -> None:
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"the round's {path.name} is missing")
        actual = _sha256_file(path)
        if digest is not None and actual != digest:
            raise ListeningStageError(f"{path} is not the file the plan names")
        files.append((kind, actual, path.stat().st_size, path))

    add(ArtifactKind.MANIFEST, folder / PLAN_FILE)
    votes = listening_event(conn, competition_id, EVENT_LISTENING_VOTES_REGISTERED)
    if votes is not None:
        add(ArtifactKind.MANIFEST, folder / VOTES_FILE, votes["votes_sha256"])
    for mix in plan.mixes:
        if not mix.heard:
            continue
        path = folder / "mixes" / mix.hotkey / f"item-{mix.item_index:03d}.wav"
        add(ArtifactKind.MINER_OUTPUT, path, mix.mix_sha256)
        add(ArtifactKind.MANIFEST, Path(f"{path}.json"), mix.record_sha256)
    return files
