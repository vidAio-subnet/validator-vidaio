"""Competition module configuration — the `competition:` section of config/default.yaml.

Holds the engine tick cadence, the human-review window, and the validation bounds a
manifest must satisfy before a competition is created (spec: design spec §04 manifest table,
§14 production bar). The manifest schema itself enforces universal invariants
(ordering, factor sums); these bounds are the operator-tunable envelope on top.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CompetitionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: How often the lifecycle engine's tick() is expected to be driven.
    tick_interval_seconds: float = Field(default=30.0, gt=0)

    #: Human review / disqualification window after scores are persisted
    #: (reviews allowed up to human_review_deadline; spec §04).
    human_review_window_hours: float = Field(default=24.0, ge=0)

    #: Audit-linkage completion gate: the AWAITING_END_TIME -> COMPLETED tick
    #: additionally requires every performance_history row — including the baseline
    #: calibration rows — to carry its audit_bundle_digest
    #: (engine.audit_linkage_gaps == []) AND, when a baseline calibration contender
    #: exists, a baseline score row for every evaluation item
    #: (repository.count_missing_calibration_rows == 0 — a baseline with zero rows
    #: must never slip past the gate). A competition failing either check stays
    #: in AWAITING_END_TIME (with a structured log line) until
    #: the audit runner links every bundle. False is allowed ONLY for tests/dev
    #: environments without an audit store; the bypass is logged on every
    #: completion. Production MUST run with True (the project design record: every scored
    #: metric must be independently recomputable from the audit store).
    require_audit_linkage: bool = True

    # ---- manifest validation bounds (defaults; see manifest.validate_against_config) ----

    #: VMAF quality-gate threshold must land inside this envelope (comp-01 uses 90
    #: with sealed per-item variants 85/89/93).
    vmaf_threshold_min: float = Field(default=50.0, ge=0, le=100)
    vmaf_threshold_max: float = Field(default=100.0, ge=0, le=100)

    #: Ceiling on the manifest's container image cap (``container_size_limit_gb``).
    #: 40 GB fits generative video models with their weights; the Modal runner measures
    #: every built image against the anchored cap in a trusted CPU sandbox.
    container_size_limit_gb_max: float = Field(default=40.0, gt=0)

    #: Ceiling on the manifest's evaluation batch-size upper bound (comp-01: 1-5).
    evaluation_batch_size_max: int = Field(default=16, ge=1)

    #: Require compression manifests to precommit their ordered hidden items (the
    #: upscaling track always does). Production enables it; the schema default stays
    #: off so previously anchored compression manifests remain loadable.
    require_item_commitments: bool = False
    #: Ceilings on a manifest's per-competition sandbox compute envelope.
    sandbox_cpu_max: float = Field(default=64.0, gt=0)
    sandbox_memory_mb_max: int = Field(default=131072, ge=256)
    sandbox_batch_timeout_seconds_max: int = Field(default=14400, ge=60)
    #: Floor on the enrollment alpha-stake gate (0 disables the floor).
    minimum_alpha_stake_min: float = Field(default=0.0, ge=0)

    #: Whether a competition on the dubbing track may be created at all. Off until the
    #: listening round's paid path has been reviewed independently and the real
    #: measurement tool has run on the code that will score.
    dubbing_enabled: bool = False

    #: A dubbing listening round that draws its items is refused unless its draw's
    #: instant (``end_time`` less ``window_hours``) is at least this many hours after
    #: ``finalization_time``: the time the entries' images are built and every entry is
    #: scored in, so that the draw is unknown until the automatic scores are fixed.
    #: 0 disables the check. The default, 48 h: the measurement takes 15 to 19 s per
    #: script line on the faster of the two machines measured and 32 to 34 s on the
    #: slower (docs/DUBBING_TRACK.md, "Time follows the lines"), one item at a time per
    #: worker, so 74 clips of about 20 lines are about 7 h per entry on the faster
    #: machine and 14 h on the slower: 48 h is about six entries on one fast worker.
    #: Raise it to the expected scoring time of the field and the workers at hand.
    listening_draw_min_scoring_hours: float = Field(default=48.0, ge=0, allow_inf_nan=False)
