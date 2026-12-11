"""The listening round in a competition's lifecycle: its events, its deadline, its files.

The rule itself is :mod:`vidaio.competition.listening` (pure). This module is what the
engine, the orchestrator and the epoch evidence share about one round of one
competition, read from the competition database:

* **Events** (append-only, in the competition's event log): the listeners the operator
  registered (``listening_listeners_registered``; the latest before the plan counts),
  the plan the orchestrator built (``listening_plan_built``, once) and the votes file
  registered for it (``listening_votes_registered``, once). The plan and the votes are
  named by digest and size; their bytes lie in the round's folder until the result and
  are published with it.
* **The deadline**: ``window_hours`` after scoring closed (the moment the competition
  entered ``AWAITING_END_TIME``). Votes are taken until then. A round that draws its
  items (``items_per_language``) builds its plan only once its draw block exists, the
  first block at or after ``end_time`` less ``window_hours`` (:func:`draw_at`), so its
  votes are taken until ``window_hours`` after the later of the close of scoring and
  that instant: until the later of the plain deadline and ``end_time``. A competition
  completes at the latest of its end time, its human-review deadline and this
  deadline, and its hidden inputs, outputs and the round's files are published only
  then, so nothing a listener could use to unblind the round is public while votes are
  taken. A manifest whose window is longer than the human-review window is refused at
  creation (:func:`vidaio.competition.manifest.validate_against_config`), so the round
  never moves a competition's completion, its running slot or the payout window that
  follows from it (a drawn round's later deadline is ``end_time`` at most, which the
  completion waits for anyway).

A competition without a listening block has none of this: every function here answers
``None`` or nothing for it.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from vidaio.competition import repository as repo
from vidaio.competition.states import Phase

__all__ = [
    "EVENT_LISTENING_LISTENERS",
    "EVENT_LISTENING_PLAN_BUILT",
    "EVENT_LISTENING_PLAN_STARTED",
    "EVENT_LISTENING_VOTES_REGISTERED",
    "PLAN_FILE",
    "VOTES_FILE",
    "completion_due",
    "draw_at",
    "listening_block",
    "listening_deadline",
    "listening_event",
    "plan_folder",
    "scoring_closed_at",
]

EVENT_LISTENING_LISTENERS = "listening_listeners_registered"
EVENT_LISTENING_PLAN_STARTED = "listening_plan_started"
EVENT_LISTENING_PLAN_BUILT = "listening_plan_built"
EVENT_LISTENING_VOTES_REGISTERED = "listening_votes_registered"

#: The round's files in its folder (the layout the operator's ``listening-*`` commands
#: read: ``plan.json``, ``label-secret``, ``mixes/<hotkey>/item-NNN.wav`` and records,
#: ``pictures/item-NNN.mp4``), and the registered votes beside them.
PLAN_FILE = "plan.json"
VOTES_FILE = "votes.json"


def listening_block(manifest: Any) -> Any | None:
    """The manifest's ``dubbing.listening`` block, or ``None``."""
    dubbing = getattr(manifest, "dubbing", None)
    return None if dubbing is None else getattr(dubbing, "listening", None)


def draw_at(manifest: Any) -> datetime | None:
    """The instant a round's draw block is fixed by (``end_time`` less ``window_hours``;
    :func:`vidaio.competition.listening.draw_instant`), or ``None`` for a round that
    hears every item and for a competition without a round."""
    block = listening_block(manifest)
    if block is None or getattr(block, "items_per_language", None) is None:
        return None
    from vidaio.competition.listening import draw_instant

    return draw_instant(manifest.end_time, block.window_hours)


def plan_folder(work_dir: str | Path, competition_id: str) -> Path:
    """Where the orchestrator keeps one competition's round until the result."""
    return Path(work_dir) / "listening" / competition_id


def listening_event(
    conn: sqlite3.Connection, competition_id: str, event_type: str
) -> dict[str, Any] | None:
    """The payload of the latest event of this type, or ``None``."""
    row = conn.execute(
        "SELECT payload_json FROM events WHERE competition_id = ? AND event_type = ?"
        " ORDER BY event_id DESC LIMIT 1",
        (competition_id, event_type),
    ).fetchone()
    if row is None:
        return None
    payload = json.loads(row["payload_json"] or "{}")
    return payload if isinstance(payload, dict) else None


def scoring_closed_at(conn: sqlite3.Connection, competition_id: str) -> datetime | None:
    """When the competition entered ``AWAITING_END_TIME`` (every score persisted)."""
    row = conn.execute(
        "SELECT created_at FROM events WHERE competition_id = ? AND event_type = 'transition'"
        " AND to_phase = ? ORDER BY event_id LIMIT 1",
        (competition_id, Phase.AWAITING_END_TIME.value),
    ).fetchone()
    return None if row is None else repo.parse_ts(row["created_at"])


def listening_deadline(
    conn: sqlite3.Connection, competition_id: str, manifest: Any
) -> datetime | None:
    """Until when the round takes votes: ``window_hours`` after scoring closed, and for a
    round that draws its items ``window_hours`` after the later of that and its draw
    instant (:func:`draw_at`), which is the later of the two deadlines and ``end_time``.
    ``None`` for a competition without a round, or before scoring has closed."""
    block = listening_block(manifest)
    if block is None:
        return None
    closed = scoring_closed_at(conn, competition_id)
    if closed is None:
        return None
    deadline = closed + timedelta(hours=float(block.window_hours))
    if draw_at(manifest) is not None:
        # the plan waits for the draw block (end_time less window_hours): the listeners
        # still get window_hours from it
        deadline = max(deadline, manifest.end_time)
    return deadline


def completion_due(
    conn: sqlite3.Connection, comp: repo.CompetitionRecord, manifest: Any | None = None
) -> datetime:
    """When a competition in ``AWAITING_END_TIME`` completes and is published: the
    latest of its end time, its human-review deadline and, with a listening round, the
    round's deadline. For every other competition this is what it always was."""
    due = comp.end_time
    if comp.human_review_deadline is not None:
        due = max(due, comp.human_review_deadline)
    if manifest is None and comp.track == "dubbing":
        manifest = repo.get_manifest(conn, comp.competition_id)
    if manifest is not None:
        deadline = listening_deadline(conn, comp.competition_id, manifest)
        if deadline is not None:
            due = max(due, deadline)
    return due
