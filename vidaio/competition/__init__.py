"""Competition core: manifest schema, phase lifecycle, persistence, event log,
human review (spec: the design spec §04-§06; locked choices: the project design record).

The sandbox runner and scoring client are later phases — only their Protocols are
defined here (vidaio.competition.interfaces).
"""

from vidaio.competition.config import CompetitionConfig
from vidaio.competition.engine import IllegalTransition, LifecycleEngine
from vidaio.competition.interfaces import (
    BUILD_IDENTITY_SCHEME,
    BatchItem,
    BatchOutput,
    BatchOutputs,
    CompetitionScoringClient,
    ContenderSpec,
    IsolationProbeReport,
    SandboxRunner,
    ScorePacket,
    logical_build_identity,
)
from vidaio.competition.manifest import (
    ArchivedBaseline,
    CompetitionManifest,
    EvaluationBatchSizeBounds,
    ManifestBoundsError,
    ScoringFactors,
    validate_against_config,
)
from vidaio.competition.item_commitment import (
    DUBBING_ITEM_COMMITMENT_DOMAIN,
    EVALUATION_ITEM_COMMITMENT_DOMAIN,
    INTERPOLATION_FRAME_FACTOR,
    INTERPOLATION_ITEM_COMMITMENT_DOMAIN,
    REMOVAL_ITEM_COMMITMENT_DOMAIN,
    REMOVAL_MASK_STREAM_INDEX,
    dubbing_item_commitment,
    evaluation_item_commitment,
    evaluation_item_preimage,
    interpolation_item_commitment,
    removal_item_commitment,
)
from vidaio.competition.repository import (
    CompetitionRecord,
    ContenderRecord,
    EnrollmentError,
    MIGRATIONS_DIR,
    ScorePacketError,
    ScorePacketPayload,
    migrate,
    verify_review_chain,
)
from vidaio.competition.review import (
    ReviewError,
    ReviewWindowClosed,
    recalculate_ranks,
    submit_review,
)
from vidaio.competition.states import (
    Phase,
    RUNNING_PHASES,
    TERMINAL_PHASES,
    TRANSITIONS,
    is_allowed,
)

__all__ = [
    "CompetitionConfig",
    "LifecycleEngine",
    "IllegalTransition",
    "CompetitionManifest",
    "ArchivedBaseline",
    "ScoringFactors",
    "EvaluationBatchSizeBounds",
    "ManifestBoundsError",
    "validate_against_config",
    "EVALUATION_ITEM_COMMITMENT_DOMAIN",
    "evaluation_item_commitment",
    "evaluation_item_preimage",
    "INTERPOLATION_FRAME_FACTOR",
    "INTERPOLATION_ITEM_COMMITMENT_DOMAIN",
    "interpolation_item_commitment",
    "REMOVAL_ITEM_COMMITMENT_DOMAIN",
    "REMOVAL_MASK_STREAM_INDEX",
    "removal_item_commitment",
    "DUBBING_ITEM_COMMITMENT_DOMAIN",
    "dubbing_item_commitment",
    "Phase",
    "RUNNING_PHASES",
    "TERMINAL_PHASES",
    "TRANSITIONS",
    "is_allowed",
    "migrate",
    "MIGRATIONS_DIR",
    "CompetitionRecord",
    "ContenderRecord",
    "EnrollmentError",
    "ScorePacketError",
    "ScorePacketPayload",
    "verify_review_chain",
    "submit_review",
    "recalculate_ranks",
    "ReviewError",
    "ReviewWindowClosed",
    "SandboxRunner",
    "BUILD_IDENTITY_SCHEME",
    "logical_build_identity",
    "CompetitionScoringClient",
    "ContenderSpec",
    "BatchItem",
    "BatchOutput",
    "BatchOutputs",
    "IsolationProbeReport",
    "ScorePacket",
]
