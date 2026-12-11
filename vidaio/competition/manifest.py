"""Competition manifest — what a competition declares (spec: design spec §04 manifest table).

The manifest is strictly validated at creation and stored verbatim on the competitions
row. `manifest_digest()` is a sha256 over canonical JSON; the audit module pre-commits
that digest on chain before enrollment opens — this module only exposes the digest.

The ``baseline`` block binds the active registry version, its archived source and
provenance, and the exact pinned Git tree used to build it.  It has no participant
identity or payout field: it is an executable quality floor, evaluated over the
same hidden item matrix but excluded from ranking by construction.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from vidaio.competition.config import CompetitionConfig
from vidaio.competition.listening import MIN_LISTENERS_FLOOR, draw_instant
from vidaio.scoring.dubbing_formula import AUDIT_MAX_FLIPS_CEILING, DubbingRules, audit_tolerances
from vidaio.scoring.dubbing_item import WHISPER_LANGUAGES
from vidaio.scoring.streaming import StreamingRules
from vidaio.scoring.upscaling_faithful_formula import UPSCALING_FAITHFUL_FACTORS
from vidaio.scoring.upscaling_generative_formula import UPSCALING_GENERATIVE_FACTORS
from vidaio.competition.item_commitment import (
    evaluation_item_commitment as evaluation_item_commitment,
)

_SHA1_HEX = r"^[0-9a-f]{40}$"
_SHA256_HEX = r"^[0-9a-f]{64}$"

#: Substrings that mark a field as payout/identity-bearing — forbidden on the baseline
#: block (non-earning calibration baseline, the project design record #1).
_BASELINE_FORBIDDEN_TOKENS = ("hotkey", "coldkey", "payout", "wallet", "reward", "emission")


class ManifestBoundsError(ValueError):
    """Manifest is schema-valid but outside the operator-configured envelope."""


class ScoringFactors(BaseModel):
    """quality / cost / length split — must sum to exactly 1.0 (comp-01: 0.6/0.0/0.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: float = Field(ge=0, le=1)
    cost_efficiency: float = Field(ge=0, le=1)
    length_coverage: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _sum_to_one(self) -> "ScoringFactors":
        total = self.quality + self.cost_efficiency + self.length_coverage
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"scoring_factors must sum to 1.0, got {total}")
        return self


class ArchivedBaseline(BaseModel):
    """Versioned archived executable floor, never a participant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=0)
    artifact_digest: str = Field(pattern=_SHA256_HEX)
    artifact_bytes: int = Field(gt=0)
    image_digest: str = Field(pattern=_SHA256_HEX)
    provenance_digest: str = Field(pattern=_SHA256_HEX)
    provenance_bytes: int = Field(gt=0)
    repo_url: str = Field(min_length=1)
    commit_sha: str = Field(pattern=_SHA1_HEX)
    tree_sha: str = Field(pattern=_SHA1_HEX)

    @model_validator(mode="before")
    @classmethod
    def _forbid_payout_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            banned = sorted(
                key
                for key in data
                if isinstance(key, str)
                and any(tok in key.lower() for tok in _BASELINE_FORBIDDEN_TOKENS)
            )
            if banned:
                raise ValueError(
                    "an archived baseline is not a participant; payout/identity fields "
                    f"are forbidden on the baseline block: {banned}"
                )
        return data


class ResultRules(BaseModel):
    """Per-competition result rules, fixed by the digest anchored before enrollment.

    * ``crown_margin`` — inclusive relative improvement over the rerun baseline that
      turns the result into a CROWN (the protocol default applies when the whole block
      is absent).
    * ``crown_min_score`` — optional absolute mean score the winner must also reach to
      CROWN. Operators raise the bar between competitions with this value (for example
      the previous winning score) instead of any mutable baseline state.
    * ``podium_min_margin`` / ``podium_min_score`` — optional inclusive conditions a
      contender must meet to hold a paid rank. A place nobody qualifies for is not
      reassigned.

    The block is public with the manifest before anyone enrolls and identical for every
    contender; nothing here can name or favour an identity.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    crown_margin: float = Field(gt=0, le=10, allow_inf_nan=False)
    crown_min_score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    podium_min_margin: float | None = Field(
        default=None, ge=-1, le=10, allow_inf_nan=False
    )
    podium_min_score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    # ---- payout policy (tokenomics v3): each field overrides the protocol default for
    # THIS competition's reward window; absent = the validator's TokenomicsConfig.
    #: Fraction of ALL miner emissions paid to the competition while its window is
    #: active (the remainder is burned), per window kind.
    crown_competition_share: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    podium_competition_share: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    #: Per-rank fractions of that pot, 1 to 5 places, summing to 1.
    crown_split: tuple[float, ...] | None = None
    podium_split: tuple[float, ...] | None = None
    #: Shares of unfilled places go to the filled ones in proportion (else: sink).
    redistribute_empty_places: bool | None = None
    #: A result with no qualifying contender closes the running window (burn until
    #: the next result) instead of leaving the previous window untouched.
    no_qualifier_closes_window: bool | None = None
    # ---- speed term (frame interpolation, faithful upscaling): a contender's score is
    # its mean item quality times ``1 - speed_weight + speed_weight * speed_score``,
    # where ``speed_score = clamp(log(speed_slow_spf / spf) / log(speed_slow_spf /
    # speed_fast_spf), 0, 1)`` and ``spf`` is the contender's measured ``run.sh`` wall
    # time summed over every batch, divided by ``speed_inserted_frames`` (all four
    # fields together, or none). A batch the contender failed counts its full
    # ``batch_timeout_seconds``. See vidaio/competition/economic_result.py.
    #: Share of the score that depends on speed: the slowest keep ``1 - weight``.
    speed_weight: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    #: Seconds per produced frame at (or under) which the speed score is 1.
    speed_fast_spf: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    #: Seconds per produced frame at (or over) which the speed score is 0.
    speed_slow_spf: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    #: Frames the contender produces over the whole hidden item matrix: interpolation
    #: = inserted frames (sum of N - 1 per item); faithful upscaling and streaming
    #: compression = output frames.
    speed_inserted_frames: int | None = Field(default=None, ge=1)
    #: Dubbing only: the speed term's unit is a second of clip. The lengths of all
    #: hidden clips added up, in seconds, takes the place of ``speed_inserted_frames``
    #: (exactly one of the two is set), and ``speed_fast_spf`` / ``speed_slow_spf`` are
    #: then seconds of run time per second of clip.
    speed_clip_seconds: float | None = Field(default=None, ge=1, allow_inf_nan=False)
    #: Largest share of a contender's items that may score 0 (a failed gate, or nothing
    #: earned over the floor) while it keeps its rank. Above it the contender's ranking
    #: score is 0, below the anchored ``podium_min_score`` (required > 0 with this rule),
    #: so it holds no paid place. Absent = no such rule.
    max_failed_item_fraction: float | None = Field(default=None, ge=0, lt=1, allow_inf_nan=False)

    _SPEED_FIELDS = ("speed_weight", "speed_fast_spf", "speed_slow_spf")
    _SPEED_UNIT_FIELDS = ("speed_inserted_frames", "speed_clip_seconds")

    @property
    def has_speed_term(self) -> bool:
        return self.speed_weight is not None

    @property
    def speed_units(self) -> float | None:
        """What the measured run time is divided by: produced frames, or seconds of
        clip for dubbing. ``None`` without a speed term."""
        if self.speed_clip_seconds is not None:
            return self.speed_clip_seconds
        return None if self.speed_inserted_frames is None else float(self.speed_inserted_frames)

    @model_validator(mode="after")
    def _ordered(self) -> "ResultRules":
        if (
            self.podium_min_margin is not None
            and self.podium_min_margin > self.crown_margin
        ):
            raise ValueError("podium_min_margin cannot exceed crown_margin")
        speed = [getattr(self, name) is not None for name in self._SPEED_FIELDS]
        units = [getattr(self, name) is not None for name in self._SPEED_UNIT_FIELDS]
        if all(units):
            raise ValueError(
                "the speed term has one unit: speed_inserted_frames or speed_clip_seconds, "
                "not both"
            )
        speed.append(any(units))
        if any(speed) and not all(speed):
            raise ValueError(
                "speed_weight, speed_fast_spf, speed_slow_spf and speed_inserted_frames "
                "are set together or not at all"
            )
        if all(speed) and not self.speed_fast_spf < self.speed_slow_spf:
            raise ValueError("speed_fast_spf must be below speed_slow_spf")
        if self.max_failed_item_fraction is not None and not (
            self.podium_min_score is not None and self.podium_min_score > 0
        ):
            raise ValueError(
                "max_failed_item_fraction needs a podium_min_score above 0 (a contender over "
                "the limit ranks with score 0 and must not qualify for a paid place)"
            )
        from vidaio.tokenomics.state import _validate_split

        for name in ("crown_split", "podium_split"):
            object.__setattr__(self, name, _validate_split(name, getattr(self, name)))
        return self


class SandboxResources(BaseModel):
    """Compute every contender gets for this competition (identical for all).

    ``batch_timeout_seconds`` bounds ONE sandbox batch, i.e. ``evaluation_batch_size``
    items; with a batch size of one it is the per-item time budget. The block is part
    of the anchored digest, so contenders know the exact envelope before they enroll.
    Absent = the operator's process-wide defaults.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    cpu: float = Field(gt=0, le=64, allow_inf_nan=False)
    memory_mb: int = Field(ge=256, le=262144)
    batch_timeout_seconds: int = Field(ge=60, le=21600)


class DubbingListening(BaseModel):
    """The listening round of a dubbing competition (vidaio/competition/listening.py):
    the order among the finalists comes from a few people listening, by a rule anyone can
    run on the published votes. Every item is heard, unless ``items_per_language`` asks
    for a draw.

    The orchestrator builds the round's plan when scoring has closed (and, with a draw,
    once its block is finalized), takes its votes until ``window_hours`` later (with a
    draw, until ``end_time`` at the earliest), and the epoch evidence orders the paid
    result by it (vidaio/competition/listening_round.py,
    vidaio/competition/orchestrator/listening_stage.py,
    economic_result.derive_competition_economics). A window longer than the
    human-review window is refused at creation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: How many entries are heard: the top ones by the automatic final score among
    #: those that clear ``result_rules.podium_min_score``.
    finalists: int = Field(ge=2, le=10)
    #: What the listeners score, each from 1 to 5.
    aspects: tuple[str, ...] = Field(min_length=1, max_length=8)
    #: Listeners the round needs: listeners whose ballots are complete on every item.
    #: With fewer the round is void and the automatic order among the finalists stands.
    #: Never under three: below that a median is one listener's word.
    min_listeners: int = Field(default=MIN_LISTENERS_FLOOR, ge=MIN_LISTENERS_FLOOR, le=50)
    #: How long the votes are waited for once automatic scoring has closed.
    window_hours: float = Field(gt=0, le=24 * 60, allow_inf_nan=False)
    #: How many items per target language the listeners hear, drawn from a seed nobody
    #: can choose: the hash of the first chain block at or after ``end_time`` less
    #: ``window_hours``, an instant the manifest holds at or after ``finalization_time``
    #: (listening.py, step 2). A language with this many items or fewer is heard whole.
    #: Absent: every item is heard (and the key is absent from the canonical JSON, so a
    #: manifest without a draw keeps its digest).
    items_per_language: int | None = Field(default=None, ge=2, le=100)

    @field_validator("aspects")
    @classmethod
    def _aspect_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("listening aspects are named once each")
        for name in value:
            if re.fullmatch(r"[a-z][a-z0-9_]{1,23}", name) is None:
                raise ValueError(f"{name!r} is not a listening aspect name (lowercase, 2 to 24)")
        return value


class DubbingCompetition(BaseModel):
    """What a dubbing competition anchors beyond the common fields.

    The track has no default rules: every limit an entry is held to is in ``rules``,
    and the block is part of the digest anchored before enrollment. Contenders therefore
    know before they enroll what is measured, against which limits, into which
    languages, and with which measurement runtime.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: The rule set: aspects, their checks, the limits on the whole track
    #: (vidaio/scoring/dubbing_formula.py).
    rules: DubbingRules
    #: The language each hidden item is dubbed into, by ``item_index``, as a code
    #: Whisper large-v3 knows (the measurement reads every line with it). Public here;
    #: every item's commitment binds its own entry of this list.
    languages: tuple[str, ...] = Field(min_length=1)
    #: The largest share of its own lines the ORIGINAL dialogue of an item may fail under
    #: ``rules``. Rules the actors themselves fail are wrong rules: an item whose
    #: original fails more is refused when it is ingested, before anything is anchored
    #: (vidaio/scoring_worker/dubbing_ingest.py). Stated here so that the bar the rules
    #: were held to is part of what a contender can read.
    original_max_failed_share: float = Field(ge=0, lt=1, allow_inf_nan=False)
    #: Lines the script marks as wordless (a scream, a laugh): when true, the validator
    #: keeps the actor's own sound there in the finished mix and an entry is expected to
    #: stay silent on them (vidaio/scoring/dubbing_mix.py). What an entry that is not
    #: silent there scores is, like everything else, a matter of ``rules``.
    keep_original_nonverbal: bool = True
    #: Commitment to the measurement runtime every score of this competition is made
    #: with: the tool's files, the model hashes, the precision, the thread count and the
    #: fixed environment (vidaio/scoring_worker/dubbing_runtime.py). A worker whose own
    #: runtime differs refuses to score.
    measure_runtime: str = Field(pattern=_SHA256_HEX)
    #: How far an auditor's value may lie from a packet's, per value: line values by
    #: name, the two track measures as ``track.<name>``. Empty: every value has to be
    #: equal, which is what two different CPUs gave. A competition states a tolerance
    #: only with a measured difference behind it; it is room for the validator as much
    #: as for the auditor.
    audit_tolerances: dict[str, float] = Field(default_factory=dict)
    #: With a stated tolerance, a pass or fail may differ between a packet and an
    #: auditor where a value lies within its tolerance of the limit. A packet with more
    #: such verdicts than this is disputed; one with fewer is reported, never clean.
    audit_max_flips: int = Field(default=0, ge=0, le=AUDIT_MAX_FLIPS_CEILING)
    #: The listening round that decides the order among the finalists; absent: none.
    listening: DubbingListening | None = None

    @field_validator("languages")
    @classmethod
    def _language_codes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for language in value:
            if language not in WHISPER_LANGUAGES:
                raise ValueError(
                    f"{language!r} is not a language code Whisper large-v3 knows"
                )
        return value

    @field_validator("audit_tolerances")
    @classmethod
    def _known_tolerances(cls, value: dict[str, float]) -> dict[str, float]:
        audit_tolerances(value)
        return dict(sorted(value.items()))


class EvaluationBatchSizeBounds(BaseModel):
    """Items per sandbox batch (comp-01: 1-5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min: int = Field(ge=1)
    max: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> "EvaluationBatchSizeBounds":
        if self.min > self.max:
            raise ValueError(f"evaluation_batch_size min ({self.min}) > max ({self.max})")
        return self


class CompetitionManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_schema_version: Literal[2] = 2
    competition_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    track: Literal["compression", "upscaling", "removal", "interpolation", "dubbing"] = (
        "compression"
    )

    # Lifecycle times (all timezone-aware; normalized to UTC on validation):
    #   start_time           SCHEDULED -> ENROLLING (gated on no other running)
    #   enrollment_deadline  last instant a contender may enroll (alpha-stake gate)
    #   finalization_time    ENROLLING -> FINALIZING_SUBMISSIONS
    #   end_time             AWAITING_END_TIME -> COMPLETED
    start_time: AwareDatetime
    enrollment_deadline: AwareDatetime
    finalization_time: AwareDatetime
    end_time: AwareDatetime

    minimum_alpha_stake: float = Field(ge=0)
    scoring_factors: ScoringFactors
    #: Quality-term selector for ranking (spec §18 worst-decile bottleneck aggregation).
    #: False (default): the quality factor multiplies the length-weighted mean — the
    #: aggregation the manifest's declared scoring_factors describe. True: it multiplies
    #: the worst-decile aggregate instead (one excellent item can never offset a failed
    #: one). BOTH aggregates are always computed and stored on the contender row
    #: (media_score_aggregate / worst_decile_aggregate); this flag only picks which one
    #: the final_score ranks on.
    use_worst_decile: bool = False
    vmaf_threshold: float = Field(ge=0, le=100)
    #: Sealed per-item threshold variants (comp-01: 85/89/93). Only the commitment to
    #: the per-item assignment is public before evaluation; values live here so the
    #: manifest digest commits to the variant set itself.
    sealed_vmaf_variants: list[float] = Field(min_length=1)
    #: Upscaling-only, ordered factor allow-list.  ``None`` is deliberately omitted
    #: from legacy compression canonical JSON so loading a pre-migration manifest
    #: does not change its already-anchored digest.
    allowed_upscale_factors: list[Literal[2, 4]] | None = None
    #: Upscaling-only scorer selector. ``"faithful"``: every output frame is compared
    #: with the sealed original and credited only for its gain over the Lanczos upscale
    #: of the served input (vidaio/scoring/upscaling_faithful.py) — no PieAPP, VMAF or
    #: file-size gate. ``"generative"``: perceptual (DISTS/LPIPS on full frames), temporal
    #: and capped no-reference quality against the sealed original, gated by
    #: low-resolution consistency with the served input and colour fidelity
    #: (vidaio/scoring/upscaling_generative.py). Absent = the inference upscaling scorer,
    #: and omitted from the canonical JSON so every anchored digest is unchanged.
    upscaling_scoring: Literal["faithful", "generative"] | None = None
    #: Compression-only scorer selector. ``"streaming"``: quality at a bitrate budget under
    #: streaming delivery rules (vidaio/scoring/streaming.py) instead of the smallest file
    #: over the VMAF threshold; the budget and rules are ``streaming_rules``. Absent = the
    #: classic compression formula; both fields are omitted from the canonical JSON then.
    compression_scoring: Literal["streaming"] | None = None
    streaming_rules: StreamingRules | None = None
    #: Ordered by ``item_index``.  Each digest commits the high-resolution reference,
    #: low-resolution miner input, and factor via ``evaluation_item_commitment``.
    #: The list itself is inside the canonical manifest digest anchored before
    #: enrollment; mutable repository metadata is therefore not an audit trust root.
    evaluation_item_commitments: list[str] | None = None
    allowed_gpus: list[str] = Field(min_length=1)
    evaluation_batch_size: EvaluationBatchSizeBounds
    #: sha256 commitment to the deterministic dataset-variant RNG seed — the hash,
    #: never the seed itself (the seed is revealed post-competition for audit).
    scoring_seed_commitment: str = Field(pattern=_SHA256_HEX)
    container_size_limit_gb: float = Field(gt=0)
    scoring_version: str = Field(min_length=1)
    baseline: ArchivedBaseline | None = None
    #: Optional per-competition crown/podium conditions. Omitted from canonical JSON
    #: when absent so every previously anchored digest is unchanged.
    result_rules: ResultRules | None = None
    #: Optional per-competition sandbox compute envelope (omitted when absent).
    sandbox_resources: SandboxResources | None = None
    #: Dubbing only: the rule set, the items' languages and the measurement runtime.
    #: Absent on every other track and omitted from the canonical JSON then.
    dubbing: DubbingCompetition | None = None

    @field_validator("start_time", "enrollment_deadline", "finalization_time", "end_time")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        # Normalize to UTC so canonical JSON (and therefore the digest) is independent
        # of the timezone representation the manifest author used.
        return value.astimezone(timezone.utc)

    @field_validator("sealed_vmaf_variants")
    @classmethod
    def _variants_in_range(cls, value: list[float]) -> list[float]:
        for v in value:
            if not 0 <= v <= 100:
                raise ValueError(f"sealed vmaf variant {v} outside [0, 100]")
        return value

    @field_validator("allowed_gpus")
    @classmethod
    def _gpus_non_empty(cls, value: list[str]) -> list[str]:
        cleaned = [g.strip() for g in value]
        if any(not g for g in cleaned):
            raise ValueError("allowed_gpus entries must be non-empty")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("allowed_gpus entries must be unique")
        return cleaned

    @field_validator("allowed_upscale_factors")
    @classmethod
    def _upscale_factors_unique(
        cls, value: list[Literal[2, 4]] | None
    ) -> list[Literal[2, 4]] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("allowed_upscale_factors entries must be unique")
        return value

    @field_validator("evaluation_item_commitments")
    @classmethod
    def _item_commitments_unique(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if any(re.fullmatch(_SHA256_HEX, digest) is None for digest in value):
            raise ValueError(
                "evaluation_item_commitments entries must be lowercase sha256 hex"
            )
        if len(set(value)) != len(value):
            raise ValueError("evaluation_item_commitments entries must be unique")
        return value

    @model_validator(mode="after")
    def _times_ordered(self) -> "CompetitionManifest":
        if not (self.start_time < self.enrollment_deadline):
            raise ValueError("start_time must be before enrollment_deadline")
        if not (self.enrollment_deadline <= self.finalization_time):
            raise ValueError("enrollment_deadline must be at or before finalization_time")
        if not (self.finalization_time < self.end_time):
            raise ValueError("finalization_time must be before end_time")
        if self.track == "upscaling":
            if not self.allowed_upscale_factors:
                raise ValueError(
                    "upscaling manifest requires non-empty allowed_upscale_factors"
                )
            if not self.evaluation_item_commitments:
                raise ValueError(
                    "upscaling manifest requires precommitted evaluation items"
                )
        elif self.allowed_upscale_factors is not None:
            raise ValueError(
                "allowed_upscale_factors is valid only for the upscaling track"
            )
        if self.upscaling_scoring is not None and self.track != "upscaling":
            raise ValueError("upscaling_scoring is valid only for the upscaling track")
        if self.compression_scoring is not None and self.track != "compression":
            raise ValueError("compression_scoring is valid only for the compression track")
        if (self.compression_scoring == "streaming") != (self.streaming_rules is not None):
            raise ValueError("streaming_rules is set exactly when compression_scoring is \"streaming\"")
        if self.upscaling_scoring == "faithful" and any(
            factor not in UPSCALING_FAITHFUL_FACTORS for factor in self.allowed_upscale_factors or ()
        ):
            raise ValueError(
                f"faithful upscaling scores the factors {list(UPSCALING_FAITHFUL_FACTORS)} only"
            )
        if self.upscaling_scoring == "generative" and any(
            factor not in UPSCALING_GENERATIVE_FACTORS for factor in self.allowed_upscale_factors or ()
        ):
            raise ValueError(
                f"generative upscaling scores the factors {list(UPSCALING_GENERATIVE_FACTORS)} only"
            )
        if (self.track == "dubbing") != (self.dubbing is not None):
            raise ValueError("the dubbing block is set exactly when the track is \"dubbing\"")
        if self.dubbing is not None and len(self.dubbing.languages) != len(
            self.evaluation_item_commitments or ()
        ):
            raise ValueError(
                "a dubbing manifest names one language per precommitted evaluation item"
            )
        if self.dubbing is not None and self.dubbing.listening is not None:
            if self.result_rules is not None and self.result_rules.podium_min_margin is not None:
                # finalists are those that clear the floor, and the round has no baseline
                # run to measure a relative margin against
                raise ValueError(
                    "a listening round takes its finalists by the absolute floor "
                    "(result_rules.podium_min_score), not by podium_min_margin"
                )
            listening = self.dubbing.listening
            if listening.items_per_language is not None and (
                draw_instant(self.end_time, listening.window_hours) < self.finalization_time
            ):
                # the draw's block has to come after the entries are closed: with
                # end_time less window_hours before finalization_time a miner could
                # still change its entry knowing which items are heard
                raise ValueError(
                    "a listening draw is fixed by the first block at or after end_time less "
                    "window_hours, and that instant has to be at or after finalization_time "
                    "(when entries are closed): move end_time later or shorten window_hours"
                )
        if (
            self.result_rules is not None
            and self.result_rules.speed_clip_seconds is not None
            and self.track != "dubbing"
        ):
            raise ValueError("speed_clip_seconds is the dubbing track's speed unit only")
        if self.result_rules is not None and self.result_rules.has_speed_term:
            if not (
                self.track in ("interpolation", "dubbing")
                or self.upscaling_scoring in ("faithful", "generative")
                or self.compression_scoring == "streaming"
            ):
                raise ValueError(
                    "the speed term is defined for the interpolation track, faithful and "
                    "generative upscaling and streaming compression only"
                )
            if self.track == "dubbing" and self.result_rules.speed_clip_seconds is None:
                raise ValueError(
                    "a dubbing speed term is priced per second of clip: set "
                    "speed_clip_seconds, not speed_inserted_frames"
                )
            if self.sandbox_resources is None:
                raise ValueError(
                    "the speed term requires anchored sandbox_resources (every contender "
                    "must be timed on the same envelope; a failed batch counts its timeout)"
                )
        if (
            self.track in ("removal", "interpolation", "dubbing")
            and not self.evaluation_item_commitments
        ):
            # The clean reference of a removal / interpolation item is sealed until
            # completion; only the precommitted input/reference pairs make the result
            # auditable.
            raise ValueError(f"{self.track} manifest requires precommitted evaluation items")
        elif self.evaluation_item_commitments is not None and not (
            self.evaluation_item_commitments
        ):
            raise ValueError(
                "evaluation_item_commitments must be omitted or non-empty"
            )
        return self

    # ---- canonical form & digest ----

    def canonical_json(self) -> str:
        """Deterministic JSON: sorted keys, no whitespace, UTC ISO-8601 datetimes."""
        payload = self.model_dump(mode="json")
        # Backward-compatible digest fence: these fields did not exist in the v1
        # compression manifest.  An absent value must not rewrite an anchored digest
        # merely because newer code loaded the old JSON.
        for field in (
            "allowed_upscale_factors",
            "evaluation_item_commitments",
            "result_rules",
            "sandbox_resources",
            "upscaling_scoring",
            "compression_scoring",
            "streaming_rules",
            "dubbing",
        ):
            if payload[field] is None:
                del payload[field]
        # The rules block serializes exactly the fields the manifest carries. A field
        # added to ResultRules later (the v3 payout policy, the speed term) is then
        # absent from an older manifest's canonical bytes, as it was when that manifest
        # was anchored: sn85-compression-001c (no policy fields) and sn85-removal-002
        # (policy fields, some explicitly null) both reproduce their anchored digests.
        if self.result_rules is not None:
            carried = self.result_rules.model_fields_set
            payload["result_rules"] = {
                key: value for key, value in payload["result_rules"].items() if key in carried
            }
        listening = (payload.get("dubbing") or {}).get("listening")
        if listening is not None and listening["items_per_language"] is None:
            # a round that hears every item keeps the bytes it had before draws existed
            del listening["items_per_language"]
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def manifest_digest(self) -> str:
        """sha256 over canonical JSON — the value pre-committed on chain (audit module)."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def validate_against_config(manifest: CompetitionManifest, cfg: CompetitionConfig) -> None:
    """Check a schema-valid manifest against the operator-configured envelope.

    Raises ManifestBoundsError on the first violation. Called by the engine before
    a competition row is created.
    """
    if not (cfg.vmaf_threshold_min <= manifest.vmaf_threshold <= cfg.vmaf_threshold_max):
        raise ManifestBoundsError(
            f"vmaf_threshold {manifest.vmaf_threshold} outside "
            f"[{cfg.vmaf_threshold_min}, {cfg.vmaf_threshold_max}]"
        )
    for v in manifest.sealed_vmaf_variants:
        if not (cfg.vmaf_threshold_min <= v <= cfg.vmaf_threshold_max):
            raise ManifestBoundsError(
                f"sealed vmaf variant {v} outside "
                f"[{cfg.vmaf_threshold_min}, {cfg.vmaf_threshold_max}]"
            )
    if manifest.container_size_limit_gb > cfg.container_size_limit_gb_max:
        raise ManifestBoundsError(
            f"container_size_limit_gb {manifest.container_size_limit_gb} exceeds "
            f"max {cfg.container_size_limit_gb_max}"
        )
    if manifest.evaluation_batch_size.max > cfg.evaluation_batch_size_max:
        raise ManifestBoundsError(
            f"evaluation_batch_size.max {manifest.evaluation_batch_size.max} exceeds "
            f"max {cfg.evaluation_batch_size_max}"
        )
    if (
        cfg.require_item_commitments
        and manifest.track in ("compression", "removal", "interpolation")
        and not manifest.evaluation_item_commitments
    ):
        raise ManifestBoundsError(
            "compression manifests must precommit their hidden items "
            "(evaluation_item_commitments); competition.require_item_commitments is on"
        )
    if manifest.sandbox_resources is not None:
        res = manifest.sandbox_resources
        if res.cpu > cfg.sandbox_cpu_max:
            raise ManifestBoundsError(
                f"sandbox_resources.cpu {res.cpu} exceeds max {cfg.sandbox_cpu_max}"
            )
        if res.memory_mb > cfg.sandbox_memory_mb_max:
            raise ManifestBoundsError(
                f"sandbox_resources.memory_mb {res.memory_mb} exceeds max "
                f"{cfg.sandbox_memory_mb_max}"
            )
        if res.batch_timeout_seconds > cfg.sandbox_batch_timeout_seconds_max:
            raise ManifestBoundsError(
                f"sandbox_resources.batch_timeout_seconds {res.batch_timeout_seconds} "
                f"exceeds max {cfg.sandbox_batch_timeout_seconds_max}"
            )
    if manifest.minimum_alpha_stake < cfg.minimum_alpha_stake_min:
        raise ManifestBoundsError(
            f"minimum_alpha_stake {manifest.minimum_alpha_stake} below "
            f"floor {cfg.minimum_alpha_stake_min}"
        )
    if manifest.track == "dubbing" and not cfg.dubbing_enabled:
        raise ManifestBoundsError(
            "the dubbing track is switched off (competition.dubbing_enabled): it is "
            "turned on only once its listening round's paid path has been reviewed and "
            "the real measurement tool has run on the code that will score"
        )
    problem = listening_draw_schedule_problem(manifest, cfg)
    if problem is not None:
        raise ManifestBoundsError(problem)
    listening = None if manifest.dubbing is None else manifest.dubbing.listening
    if listening is not None and listening.window_hours > cfg.human_review_window_hours:
        # the round closes inside the human-review window the lifecycle waits for
        # anyway: it never moves a competition's completion, its running slot or the
        # payout window that follows from it
        raise ManifestBoundsError(
            f"dubbing.listening.window_hours {listening.window_hours} is longer than the "
            f"human-review window ({cfg.human_review_window_hours} h)"
        )


def listening_draw_schedule_problem(
    manifest: CompetitionManifest, cfg: CompetitionConfig
) -> str | None:
    """Why a dubbing listening round that draws its items leaves too little time to
    score before its draw (``competition.listening_draw_min_scoring_hours``), or
    ``None``. The draw's block is the first at or after ``end_time`` less
    ``window_hours``, a fixed instant; a scoring that closes after it has run its last
    part with the draw known. Refusing such a schedule at creation keeps the instant
    fixed (keying it to the close of scoring would let the operator choose it)."""
    listening = None if manifest.dubbing is None else manifest.dubbing.listening
    hours = float(cfg.listening_draw_min_scoring_hours)
    if listening is None or listening.items_per_language is None or hours <= 0:
        return None
    instant = draw_instant(manifest.end_time, listening.window_hours)
    available = (instant - manifest.finalization_time).total_seconds() / 3600
    if available >= hours:
        return None
    return (
        f"the listening draw's instant (end_time less window_hours, {instant.isoformat()}) is "
        f"{available:g} h after finalization_time; competition.listening_draw_min_scoring_hours "
        f"asks for {hours:g} h to build and score every entry before the draw is known: move "
        "end_time later or shorten window_hours"
    )
