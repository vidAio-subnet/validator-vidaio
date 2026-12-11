"""What the epoch evidence and an auditor hold a listening round to, beyond the plan and
votes the competition input binds by digest.

* :func:`manifest_binding_problems`: a competition input carries a listening round
  exactly when its anchored manifest has one, with the manifest's finalist seats,
  listeners and draw (``items_per_language``); the plan's aspects are the manifest's, it draws exactly when the manifest
  does (as many items per language, fixed at the manifest's instant), and its items are
  the input's, in order: every one, or the draw its block gives. Without this a round
  could be attached to a competition anchored without one.
* :func:`verify_draw_on_chain`: a drawn plan's block is the chain's first block at or
  after the manifest's draw instant (``end_time`` less ``window_hours``), with the
  plan's hash. With the check above, the items heard are then fixed by anchored data
  and the chain alone (vidaio/competition/listening.py, step 2).
* :func:`candidate_packet_scores`: every candidate of the plan is tied to this
  competition by its audit bundles, one per item: each bundle names this manifest,
  the item, the candidate's hotkey, the packet and the output the plan lists, and binds
  the item's committed preimage. For a candidate that is not a subject of the result
  (gone from the close-block census since the plan was made) the packets are read and
  must name this competition's challenge and item, the track, the hotkey and the
  output; their scores are returned, and the derivation computes the candidate's
  automatic score from them.

Store reads only, and chain reads for the draw; a file that cannot be fetched raises the
store's error (an auditor reports that as unverified), anything that is not what it
should be raises ``ValueError``. A draw block the chain cannot show raises
:class:`DrawUnavailable` (unverified), one that is not the plan's :class:`DrawMismatch`.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from vidaio.audit.bundle import AuditBundle
from vidaio.audit.store import ArtifactKind
from vidaio.competition.anchor_evidence import (
    CompetitionAnchorMismatch,
    CompetitionAnchorUnavailable,
)
from vidaio.competition.listening import draw_instant, draw_problems, items_heard
from vidaio.scoring.result import ItemScore

__all__ = [
    "DrawMismatch",
    "DrawUnavailable",
    "candidate_packet_scores",
    "manifest_binding_problems",
    "verify_draw_on_chain",
]


class DrawUnavailable(CompetitionAnchorUnavailable):
    """The chain could not show a drawn plan's block (unverified, not wrong)."""


class DrawMismatch(CompetitionAnchorMismatch):
    """The chain shows that a drawn plan's block is not the draw's block."""


_MAX_BUNDLE_BYTES = 4 * 1024 * 1024
_MAX_PACKET_BYTES = 4 * 1024 * 1024


def manifest_binding_problems(manifest: Any, competition_input: Any, plan: Any | None) -> list[str]:
    """Where a competition input's listening round is not the one its anchored manifest
    names (``plan``: the bound plan, ``None`` when it binds none). Empty when it fits."""
    dubbing = getattr(manifest, "dubbing", None)
    block = None if dubbing is None else dubbing.listening
    bound = getattr(competition_input, "listening", None)
    if (block is None) != (bound is None):
        return [
            "the competition input carries a listening round its anchored manifest does not"
            if block is None
            else "the anchored manifest has a listening round the competition input does not carry"
        ]
    if block is None:
        return []
    problems = []
    if (bound.finalists, bound.min_listeners) != (block.finalists, block.min_listeners):
        problems.append(
            "the listening round's seats or listeners are not the anchored manifest's "
            f"({bound.finalists}, {bound.min_listeners} against {block.finalists}, {block.min_listeners})"
        )
    bound_draw = getattr(bound, "items_per_language", None)
    anchored_draw = getattr(block, "items_per_language", None)
    if bound_draw != anchored_draw:
        problems.append(
            "the listening round's draw is not the anchored manifest's "
            f"({bound_draw} items per language against {anchored_draw})"
        )
    if plan is not None:
        if plan.manifest_sha256 != competition_input.manifest_digest:
            problems.append("the listening plan names another manifest")
        if tuple(plan.aspects) != tuple(block.aspects):
            problems.append("the listening plan's aspects are not the anchored manifest's")
        per_language = getattr(block, "items_per_language", None)
        problems += draw_problems(
            plan,
            items_per_language=per_language,
            draw_at=None if per_language is None else _draw_instant(manifest),
        )
        every = [
            (i.item_index, i.item_commitment, i.dubbing_language) for i in competition_input.items
        ]
        listed = [(i.item_index, i.item_commitment, i.language) for i in plan.items]
        if plan.draw is None and listed != every:
            problems.append("the listening plan's items are not the competition's, in order")
        elif plan.draw is not None and listed != list(items_heard(every, plan.draw)):
            problems.append(
                "the listening plan's items are not the competition's items its draw's block gives"
            )
    return problems


def _draw_instant(manifest: Any) -> datetime:
    return draw_instant(manifest.end_time, manifest.dubbing.listening.window_hours)


def verify_draw_on_chain(chain: Any, plan: Any, manifest: Any) -> None:
    """Hold a drawn plan's block to the chain: it is finalized, its hash is the plan's
    seed, its timestamp is at or after the manifest's draw instant (``end_time`` less
    ``window_hours``) and the timestamp of the block before it is not; and the plan
    draws the manifest's number of items per language. So the plan's
    block is the one block the anchored manifest and the chain give, whoever built the
    plan and whenever. A plan that hears every item has nothing to check here (that it
    draws exactly when the manifest does is :func:`manifest_binding_problems`).

    Block timestamps only increase, so the block before being earlier than the instant
    makes the plan's block the first. Read seams: ``finalized_block``, ``block_hash``,
    ``block_time``. A missing seam, a failed read or a block not finalized raises
    :class:`DrawUnavailable`; a readable chain that contradicts the plan raises
    :class:`DrawMismatch`."""
    draw = getattr(plan, "draw", None)
    if draw is None:
        return
    dubbing = getattr(manifest, "dubbing", None)
    block = None if dubbing is None else dubbing.listening
    if block is None or getattr(block, "items_per_language", None) is None:
        raise DrawMismatch("the listening plan draws its items and the anchored manifest does not")
    if draw.items_per_language != block.items_per_language:
        raise DrawMismatch(
            f"the listening plan draws {draw.items_per_language} items per language, the "
            f"anchored manifest {block.items_per_language}"
        )
    at = _draw_instant(manifest)
    if draw.at != at:
        raise DrawMismatch("the listening plan's draw is not fixed at the anchored manifest's instant")
    readers = {
        name: getattr(chain, name, None) for name in ("finalized_block", "block_hash", "block_time")
    }
    missing = sorted(name for name, reader in readers.items() if not callable(reader))
    if missing:
        raise DrawUnavailable(
            "the chain adapter cannot show the listening draw's block; missing " + ", ".join(missing)
        )

    def read(name: str, *args: Any) -> Any:
        try:
            return readers[name](*args)
        except Exception as exc:  # transport, decoding, pruned state: unverified
            raise DrawUnavailable(
                f"{name}{args} is unavailable: {type(exc).__name__}: {exc}"
            ) from exc

    def time_of(number: int) -> datetime:
        value = read("block_time", number)
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise DrawUnavailable(f"block {number} has no readable, timezone-aware time")
        return value

    finalized = int(read("finalized_block"))
    if finalized < draw.block:
        raise DrawUnavailable(
            f"the listening draw's block {draw.block} is not finalized (finalized: {finalized})"
        )
    observed = read("block_hash", draw.block)
    if observed is None:
        raise DrawUnavailable(f"block {draw.block} has no readable hash")
    observed = str(observed).lower().removeprefix("0x")
    if re.fullmatch(r"[0-9a-f]{64}", observed) is None:
        raise DrawUnavailable(f"block {draw.block}'s hash is not 32 bytes of hex")
    if observed != draw.block_hash:
        raise DrawMismatch(f"block {draw.block}'s hash is not the listening plan's seed")
    if time_of(draw.block) < at:
        raise DrawMismatch(
            f"the listening draw's block {draw.block} comes before the draw's instant {at.isoformat()}"
        )
    if draw.block > 0 and time_of(draw.block - 1) >= at:
        raise DrawMismatch(
            f"the listening draw's block {draw.block} is not the first at or after the draw's "
            f"instant {at.isoformat()}: block {draw.block - 1} already is"
        )


def candidate_packet_scores(store: Any, competition_input: Any, plan: Any) -> dict[str, float]:
    """Check every candidate's bundles against this competition and return the scores of
    the packets of the candidates that are not subjects of the result."""
    subjects = {
        subject.hotkey for subject in competition_input.subjects if subject.role == "contender"
    }
    items = tuple(competition_input.items)
    scores: dict[str, float] = {}
    for candidate in plan.candidates:
        rows = (candidate.packet_digests, candidate.audit_bundle_digests, candidate.output_digests)
        if any(len(row) != len(items) for row in rows):
            raise ValueError(
                f"listening candidate {candidate.hotkey!r} does not name one packet, bundle and "
                "output per item"
            )
        for item, packet_digest, bundle_digest, output_digest in zip(items, *rows, strict=True):
            bundle = AuditBundle.model_validate_json(
                store.get_digest_limited(
                    ArtifactKind.AUDIT_BUNDLE, bundle_digest, max_bytes=_MAX_BUNDLE_BYTES
                )
            )
            if bundle.bundle_digest() != bundle_digest:
                raise ValueError(f"listening candidate bundle {bundle_digest} is not itself")
            identity = (
                bundle.challenge_id,
                bundle.item_id,
                bundle.miner_hotkey,
                bundle.score_packet.digest,
                bundle.manifest.digest,
                bundle.commitment_hash,
                bundle.miner_output.digest,
            )
            expected = (
                item.challenge_id,
                item.item_id,
                candidate.hotkey,
                packet_digest,
                competition_input.manifest_digest,
                item.threshold_commitment,
                output_digest,
            )
            if identity != expected:
                raise ValueError(
                    f"listening candidate {candidate.hotkey!r} bundle {bundle_digest} is not of this "
                    "competition's item, entry, packet and output"
                )
            binding = bundle.competition_item
            if bundle.stage.value != "competition_sealed" or binding is None or (
                binding.item_index,
                binding.input_sha256,
                binding.reference_sha256,
                binding.dubbing_language,
                binding.item_commitment,
            ) != (
                item.item_index,
                item.input_sha256,
                item.reference_sha256,
                item.dubbing_language,
                item.item_commitment,
            ):
                raise ValueError(
                    f"listening candidate {candidate.hotkey!r} bundle {bundle_digest} does not bind "
                    "the committed evaluation item"
                )
            if candidate.hotkey in subjects:
                continue  # a subject's packets are read and recomputed as a subject's
            packet = ItemScore.model_validate_json(
                store.get_digest_limited(
                    ArtifactKind.SCORE_PACKET, packet_digest, max_bytes=_MAX_PACKET_BYTES
                )
            )
            if (
                packet.challenge_id,
                packet.item_id,
                packet.track,
                packet.miner_hotkey,
                packet.content_digest,
            ) != (
                item.challenge_id,
                item.item_id,
                competition_input.track,
                candidate.hotkey,
                output_digest,
            ):
                raise ValueError(
                    f"listening candidate {candidate.hotkey!r} packet {packet_digest} is not this "
                    "competition's packet of that entry and item"
                )
            scores[packet_digest] = packet.score
    return scores
