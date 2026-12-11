"""ItemScore — the audit-grade per-item record (spec §08: independently recomputable).

Carries everything a third party needs to recompute the score from the audit store:
every metric input value, the full formula breakdown, gate outcomes with reason codes,
backend versions, the canonicalization plan digest, the derived PieAPP start frame and
a digest of the scoring config in force. Round-trips losslessly through JSON.
"""

from __future__ import annotations

import hashlib
import math
from typing import Annotated, Union

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from vidaio.scoring.compression import CompressionBreakdown
from vidaio.scoring.config import ScoringConfig
from vidaio.scoring.dubbing_formula import DubbingBreakdown
from vidaio.scoring.gates import GateSkip, ValidityViolation
from vidaio.scoring.upscaling import UpscalingBreakdown
from vidaio.scoring.interpolation_formula import InterpolationBreakdown
from vidaio.scoring.upscaling_faithful_formula import UpscalingFaithfulBreakdown
from vidaio.scoring.upscaling_generative_formula import UpscalingGenerativeBreakdown
from vidaio.scoring.removal_formula import RemovalBreakdown
from vidaio.scoring.streaming import StreamingBreakdown

Breakdown = Annotated[
    Union[
        CompressionBreakdown,
        UpscalingBreakdown,
        RemovalBreakdown,
        InterpolationBreakdown,
        UpscalingFaithfulBreakdown,
        StreamingBreakdown,
        UpscalingGenerativeBreakdown,
        DubbingBreakdown,
    ],
    Field(discriminator="kind"),
]


def config_digest(config: ScoringConfig) -> str:
    """sha256 of the canonical JSON dump of the scoring config in force."""
    return hashlib.sha256(config.model_dump_json().encode("utf-8")).hexdigest()


#: ScoringConfig fields added with the object-removal track. A release before it
#: serialized the same config without them, so witness evidence minted by that
#: release carries the digest of the dump that excludes exactly these fields.
REMOVAL_CONFIG_FIELDS = frozenset(
    {
        "removal_weights",
        "removal_psnr_margin_db",
        "removal_psnr_span_db",
        "removal_warp_cap_factor",
        "removal_warp_floor",
        "removal_outside_tolerance",
        "removal_lpips_stride",
        "removal_lpips_max_side",
    }
)


#: ScoringConfig fields added with the frame-interpolation track (same reasoning as
#: :data:`REMOVAL_CONFIG_FIELDS`: the release before it dumped the config without them).
INTERPOLATION_CONFIG_FIELDS = frozenset(
    {
        "interpolation_weights",
        "interpolation_psnr_span_db",
        "interpolation_kept_tolerance",
        "interpolation_lpips_stride",
        "interpolation_lpips_max_side",
    }
)

#: ScoringConfig fields added with the faithful upscaling scorer (competition 004; after
#: :data:`INTERPOLATION_CONFIG_FIELDS`).
UPSCALING_FAITHFUL_CONFIG_FIELDS = frozenset(
    {
        "upscaling_faithful_weights",
        "upscaling_faithful_psnr_span_db",
        "upscaling_faithful_lpips_stride",
        "upscaling_faithful_lpips_max_side",
    }
)

#: ScoringConfig fields added with streaming compression (competition 005).
STREAMING_CONFIG_FIELDS = frozenset({"streaming_vmaf_floor", "streaming_rate_tolerance"})

#: Everything the competition-004 release added (faithful upscaling + streaming compression
#: ship together, so the release before it computed the digest without all of them).
COMP004_RELEASE_CONFIG_FIELDS = UPSCALING_FAITHFUL_CONFIG_FIELDS | STREAMING_CONFIG_FIELDS

#: ScoringConfig fields added with the generative upscaling scorer (competition 006; after
#: :data:`COMP004_RELEASE_CONFIG_FIELDS`).
UPSCALING_GENERATIVE_CONFIG_FIELDS = frozenset(
    {
        "upscaling_generative_weights",
        "upscaling_generative_anchors",
        "upscaling_generative_fr_frames",
        "upscaling_generative_fr_max_side",
        "upscaling_generative_temporal_max_side",
        "upscaling_generative_warp_floor",
        "upscaling_generative_nr_cap",
        "upscaling_generative_lowres_psnr_min_db",
        "upscaling_generative_lowres_psnr_floor_db",
        "upscaling_generative_lowres_blur_sigma",
        "upscaling_generative_color_delta_e_max",
        "upscaling_generative_color_max_side",
        "upscaling_generative_delivery_encode",
        "upscaling_generative_delivery_crf",
    }
)

#: Everything the competition-006 release added.
COMP006_RELEASE_CONFIG_FIELDS = UPSCALING_GENERATIVE_CONFIG_FIELDS

#: Config generations, oldest addition first. Each prefix of exclusions reproduces the
#: digest an earlier release computed for the same settings.
_CONFIG_FIELD_GENERATIONS = (
    REMOVAL_CONFIG_FIELDS,
    INTERPOLATION_CONFIG_FIELDS,
    COMP004_RELEASE_CONFIG_FIELDS,
    COMP006_RELEASE_CONFIG_FIELDS,
)


def accepted_config_digests(config: ScoringConfig) -> frozenset[str]:
    """Config digests under which stored witness evidence is valid for ``config``.

    The current digest, plus the digest every earlier release computed for the same
    settings (pre-interpolation, pre-removal). Evidence committed before a roll that
    added config fields is re-verified by the next finalized epoch, so it must stay
    verifiable.
    """
    digests = {config_digest(config)}
    excluded: set[str] = set()
    for fields in reversed(_CONFIG_FIELD_GENERATIONS):
        excluded |= fields
        digests.add(
            hashlib.sha256(config.model_dump_json(exclude=set(excluded)).encode("utf-8")).hexdigest()
        )
    return frozenset(digests)


class ItemScore(BaseModel):
    """One scored item, with gates-first zeroing except for witnessed content shares.

    See :func:`compose_item_score` for the content equal-share exception.
    """

    model_config = {"frozen": True}

    # identity
    item_id: str
    challenge_id: str
    track: str
    miner_hotkey: str | None = None
    content_digest: str | None = None

    # outcome
    #: Bounded by construction: finite and in [0, 1]. An Infinity/NaN packet must be
    #: unconstructible AND unparseable (``from_json`` rejects it too) — an unbounded
    #: score would otherwise flow into ranking before the audit recompute catches it.
    score: float
    gate_passed: bool
    violations: list[ValidityViolation] = Field(default_factory=list)
    #: Checks consciously disabled by config (e.g. ``require_secondary_vmaf=False``) —
    #: persisted so the audit packet itself shows which gates did NOT run and why,
    #: rather than leaving that only on the transient GateContext.
    skips: list[GateSkip] = Field(default_factory=list)
    breakdown: Breakdown | None = None

    # raw metric inputs (everything the recompute needs, beyond the breakdown)
    metrics: dict[str, float | int | str | None] = Field(default_factory=dict)

    # provenance
    #: pins the packet to the scorer that produced it; the audit layer compares it
    #: against AuditBundle.scorer_version during verification.
    scorer_version: str | None = None
    backend_versions: dict[str, str] = Field(default_factory=dict)
    canonicalization_plan_digest: str | None = None
    pieapp_start_frame: int | None = None
    scoring_config_digest: str | None = None

    # Additive decoded-content evidence. Old packets omit all three fields so
    # their serialized bytes and encoded ``content_digest`` remain unchanged.
    canonical_content_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    content_fingerprint: tuple[Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")], ...] | None = Field(
        default=None, min_length=32, max_length=32
    )
    encoded_size: int | None = Field(default=None, strict=True, gt=0)

    @model_validator(mode="after")
    def _complete_content_evidence(self) -> "ItemScore":
        present = tuple(value is not None for value in (
            self.canonical_content_digest, self.content_fingerprint, self.encoded_size
        ))
        if any(present) and not all(present):
            raise ValueError("canonical content evidence must contain all three fields")
        return self

    @model_serializer(mode="wrap")
    def _serialize_compatible(self, handler):
        value = handler(self)
        for name in ("canonical_content_digest", "content_fingerprint", "encoded_size"):
            if getattr(self, name) is None:
                value.pop(name, None)
        return value

    @field_validator("score")
    @classmethod
    def _score_bounded(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"score must be finite, got {value!r}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {value!r}")
        return value

    def to_json(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_json(cls, payload: str) -> "ItemScore":
        return cls.model_validate_json(payload)


def compose_item_score(
    *,
    item_id: str,
    challenge_id: str,
    track: str,
    gate_passed: bool,
    violations: list[ValidityViolation],
    breakdown: (
        CompressionBreakdown
        | UpscalingBreakdown
        | RemovalBreakdown
        | InterpolationBreakdown
        | UpscalingFaithfulBreakdown
        | StreamingBreakdown
        | UpscalingGenerativeBreakdown
        | DubbingBreakdown
        | None
    ),
    config: ScoringConfig,
    skips: list[GateSkip] | None = None,
    miner_hotkey: str | None = None,
    content_digest: str | None = None,
    canonical_content_digest: str | None = None,
    content_fingerprint: tuple[str, ...] | None = None,
    encoded_size: int | None = None,
    metrics: dict[str, float | int | str | None] | None = None,
    backend_versions: dict[str, str] | None = None,
    canonicalization_plan_digest: str | None = None,
    pieapp_start_frame: int | None = None,
    scorer_version: str | None = None,
    shared_score: float | None = None,
    scoring_config_digest: str | None = None,
) -> ItemScore:
    """Assemble the final ItemScore, enforcing gates-first zeroing.

    The score is ``breakdown.final`` ONLY when every gate passed; any violation forces
    0.0 regardless of how good the metrics were. A breakdown-internal zero reason
    (e.g. the compression rate case) also yields 0 via ``breakdown.final == 0``.

    ``skips`` is threaded from ``GateContext.skips`` so consciously-disabled checks
    become part of the persisted audit packet, not transient pipeline state.

    ``shared_score`` replaces the computed score regardless of ``gate_passed``.
    The only legitimate producer is the content equal-share rule; the packet must
    then carry the ``content_duplicate_witness`` metric.

    ``scoring_config_digest`` re-mints a witness packet under the digest its round
    evidence recorded; it must be one of :func:`accepted_config_digests`.
    """
    if gate_passed and breakdown is not None:
        score = breakdown.final
    else:
        score = 0.0
    if shared_score is not None:
        if not 0.0 < shared_score <= 1.0:
            raise ValueError("shared_score must be in (0, 1]")
        if metrics is None or "content_duplicate_witness" not in metrics:
            raise ValueError("shared_score requires the content_duplicate_witness metric")
        score = shared_score
    if scoring_config_digest is None:
        scoring_config_digest = config_digest(config)
    elif scoring_config_digest not in accepted_config_digests(config):
        raise ValueError("scoring_config_digest is not an accepted digest of the config in force")
    return ItemScore(
        item_id=item_id,
        challenge_id=challenge_id,
        track=track,
        miner_hotkey=miner_hotkey,
        content_digest=content_digest,
        canonical_content_digest=canonical_content_digest,
        content_fingerprint=content_fingerprint,
        encoded_size=encoded_size,
        score=score,
        gate_passed=gate_passed,
        violations=violations,
        skips=list(skips) if skips else [],
        breakdown=breakdown,
        metrics=metrics or {},
        scorer_version=scorer_version,
        backend_versions=backend_versions or {},
        canonicalization_plan_digest=canonicalization_plan_digest,
        pieapp_start_frame=pieapp_start_frame,
        scoring_config_digest=scoring_config_digest,
    )
