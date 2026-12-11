"""Scoring worker — the HTTP service that turns one miner output into an ItemScore.

POST /score executes the full honest pipeline over the shared-filesystem artifacts
named by :class:`~vidaio.services.protocol.ScoreRequest`:

  0. admission: the request must be for THIS scorer (409 otherwise, see
     "Scorer identity" below) and must win a concurrency slot within
     ``queue_wait_timeout_seconds`` (503 + Retry-After otherwise);
  1. verify-then-snapshot EVERY input: hash the bytes through a single
     symlink-refusing descriptor and copy them, from that same descriptor, into
     a private read-only working copy (:mod:`vidaio.scoring_worker.inputs`). Any
     mismatch, missing file, symlink or non-regular file is a 422 typed
     rejection; nothing unverified is ever scored, and nothing but the private
     copies is ever read again — the bytes that were verified are exactly the
     bytes that get measured. Because that step COPIES, it is bounded on three
     axes before and during the copy: per file (422), per request (413) and
     per worker across all live requests (503 + Retry-After), so no caller can
     amplify its way through the scoring volume;
  2. probe the originals — the gate facts (codec, bytes) AND the geometry that
     says how large step 3 is about to become;
  3. canonicalize reference + miner input + candidate via the scoring module's argv plans
     (executed by :class:`~vidaio.scoring.backends_real.CanonicalizeExecutor`;
     y4m/rawvideo output — genuinely lossless, so no encoder default can slip a
     lossy re-encode into the comparison). Raw video is ~1000x its encoding, so
     the size of both outputs is PROJECTED from step 2 and reserved against the
     same worker-wide scratch budget before ffmpeg runs (413 if it can never fit,
     503 + Retry-After if it just does not fit now) and bounded again while it
     runs (the process group dies if the projection was wrong);
  4. probe the canonical files (stream-consistency facts), fold
     ``validate_stream`` violations in;
  5. measure metrics per track — compression: primary + secondary-model VMAF
     (model-delta gate) and the byte ratio; upscaling: PieAPP at the
     deterministically derived start frame plus the VMAF gate runs;
  6. run the standard gate pipeline and compose the audit-grade
     :class:`~vidaio.scoring.result.ItemScore` — exact JSON bytes + sha256 back as
     :class:`~vidaio.services.protocol.ScoreResponse`.

Bounded scratch: every file a request creates lives under ONE per-request
directory — the snapshots, the canonicalized y4m, and the temp dirs libvmaf makes
for its JSON logs — and every one of them is reserved against the shared
:class:`~vidaio.scoring_worker.inputs.ScratchBudget` before it exists. The
directory dies with the request, its reservation is released after the directory
is gone, and whatever a crash leaves behind is reclaimed by the startup sweep.

Honesty boundaries: a backend whose pinned dependency/model cache is not configured
yields a 501 typed error, NEVER a substituted score; media-tool failures
are 502; budget overruns are 504. The only 200s are genuinely measured packets
(gate-failed packets included — a zero with reasons is a measurement).

Scorer identity: the worker stamps ITS OWN ``scorer_version``
(:func:`effective_scorer_version` — the configured name plus a digest of the
scoring configuration and canonical payout runtime that produced the score),
never the caller's. A request
that carries a *different* ``scorer_version`` is refused with 409: a validator
expecting scorer X must not silently receive packets measured by scorer Y, since
the audit bundle cross-checks packet against bundle scorer version. Callers that
do not care may omit the field; the worker's value is discoverable on /healthz.

Bounded work: the per-request budget starts when the request WINS a concurrency
slot, and a timeout kills that request's ffmpeg process groups
(:class:`~vidaio.scoring.backends_real.MediaProcessScope`). The slot is released
only once the worker thread has genuinely finished or died, so ``max_concurrent``
is a hard bound on real CPU/disk load — not merely on coroutines that are still
being awaited.

The one sanctioned diagnostic mode is ``scoring_worker.perceptual_checks="skip"``
(config.py): the three perceptual manipulation gates are consciously NOT run and
each records a GateSkip in the packet naming the flag. That keeps an explicit
failure-injection/diagnostic composition runnable while every such packet remains
distinguishable from one that actually passed those checks. Production keeps the
default "required" deterministic CPU implementation.

Recomputability: every field of the packet is a pure function of the request and
the pinned tool versions — no timestamps, no host paths (the canonicalization
digest recorded is the path-independent *template* digest), no randomness — so
re-scoring the same artifacts yields byte-identical packet JSON and digest.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from typing import Any, Callable, Generator, Mapping

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Counter, Histogram

from vidaio.audit.canonical import canonical_json_bytes, sha256_hex
from vidaio.core import log_fields, section
from vidaio.scoring.interpolation_formula import INTERPOLATION_FRAME_FACTOR
from vidaio.scoring.streaming import (
    StreamingRules,
    score_streaming,
    streaming_target_kbps,
    streaming_violations,
)
from vidaio.scoring_worker.streaming_backend import (
    FfprobeStreamingBackend,
    StreamingMeasurementError,
    StreamingPacketBackend,
)
from vidaio.scoring_worker.upscaling_faithful_backend import (
    CpuUpscalingFaithfulBackend,
    UpscalingFaithfulCancelled,
    UpscalingFaithfulInputError,
    UpscalingFaithfulMeasurementError,
    UpscalingFaithfulMetricsBackend,
)
from vidaio.scoring.upscaling_faithful_formula import (
    UPSCALING_FAITHFUL_FACTORS,
    score_upscaling_faithful,
)
from vidaio.scoring_worker.upscaling_generative_backend import (
    CpuUpscalingGenerativeBackend,
    UpscalingGenerativeCancelled,
    UpscalingGenerativeInputError,
    UpscalingGenerativeMeasurementError,
    UpscalingGenerativeMetricsBackend,
)
from vidaio.scoring.upscaling_generative import fr_sampling_stride
from vidaio.scoring.upscaling_generative_formula import (
    UPSCALING_GENERATIVE_FACTORS,
    score_upscaling_generative,
)
from vidaio.scoring_worker.dubbing_backend import (
    DubbingMeasureSettings,
    SubprocessDubbingBackend,
)
from vidaio.scoring_worker.dubbing_pipeline import (
    DubbingScoring,
    FfmpegAudioDecoder,
    RequestBudget,
    score_dubbing_request,
    use_request_budget,
)
from vidaio.scoring_worker.interpolation_backend import (
    CpuInterpolationBackend,
    InterpolationCancelled,
    InterpolationInputError,
    InterpolationMeasurementError,
    InterpolationMetricsBackend,
)
from vidaio.scoring_worker.removal_backend import (
    CpuRemovalBackend,
    RemovalCancelled,
    RemovalInputError,
    RemovalMeasurementError,
    RemovalMetricsBackend,
)
from vidaio.scoring import (
    TRACK_COMPRESSION,
    TRACK_UPSCALING,
    TRACK_REMOVAL,
    TRACK_INTERPOLATION,
    TRACK_DUBBING,
    GateContext,
    MediaInfo,
    PerceptualCheckBackend,
    PieAppBackend,
    ProbeBackend,
    ReasonCode,
    ScoringConfig,
    ValidityViolation,
    VmafBackend,
    build_canonicalization_plan,
    untagged_color_fill,
    compose_item_score,
    score_removal,
    score_interpolation,
    default_pipeline,
    derive_pieapp_start_frame,
    pipeline_without_perceptual_checks,
    plan_template_digest,
    score_compression,
    score_upscaling,
    usable_frames,
    validate_stream,
)
from vidaio.scoring.backends_real import (
    CanonicalizationTooLarge,
    CanonicalizeExecutor,
    CpuPerceptualCheckBackend,
    FfmpegVmafBackend,
    FfprobeBackend,
    MediaProcessScope,
    MediaToolError,
    MediaToolTimeout,
    MediaWorkCancelled,
    MetricLogTooLarge,
    NotConfiguredError,
    PieAppTorchBackend,
    current_process_scope,
    detect_tool_versions,
    use_media_scratch,
    use_metric_log_limit,
    use_process_scope,
)
from vidaio.scoring.backends_real import _run as _run_media_tool
from vidaio.scoring.gates import upscaling_generative_violations
from vidaio.scoring.media_inputs import UNTRUSTED_INPUT_ARGS
from vidaio.scoring.content_fingerprint import (
    CONTENT_FINGERPRINT_VERSION,
    ContentFingerprintCancelled,
    ContentFingerprintUnavailable,
    compute_canonical_content,
)
from vidaio.scoring.plane_psnr import ChromaResidual, PlanePsnrError, chroma_residual
from vidaio.scoring.result import ItemScore, config_digest
from vidaio.scoring_worker.config import ScoringWorkerConfig
from vidaio.scoring_worker.inputs import (
    WORK_PREFIX,
    ByteLimits,
    InputSnapshot,
    ScoreRejected,
    ScratchBudget,
    ScratchLease,
    SnapshotCancelled,
    measure_scratch_entries,
    projected_canonical_bytes,
    projected_frame_count,
    projected_metric_log_bytes,
    snapshot_request_inputs,
    sweep_work_dir,
)
from vidaio.scoring_worker.runtime_identity import (
    canonical_release_marker_present,
    complete_payout_backend_versions,
    initialize_canonical_torch_cpu_runtime,
    payout_runtime_attestation,
    require_attested_backend_versions,
    require_canonical_release_runtime,
    runtime_backend_stamp,
    runtime_commitment_digest,
)
from vidaio.services.base import BaseService
from vidaio.services.protocol import ScoreRequest, ScoreResponse

_TRACKS = (TRACK_COMPRESSION, TRACK_UPSCALING, TRACK_REMOVAL, TRACK_INTERPOLATION, TRACK_DUBBING)

# Bump whenever scoring semantics change without a ScoringConfig field changing.
# v2: VMAF model-delta pair moved from pristine-reference to miner-input basis.
# v3: required tone/grayscale/chroma checks became deterministic CPU metrics.
# v4: tone/grayscale/chroma gates moved to the canonical miner-input basis too.
SCORING_PIPELINE_VERSION = 4

#: Same name the service logger uses (BaseService: ``get_logger(self.name)``),
#: for the module-level paths (app factory, executor threads) that log without a
#: service instance in hand.
_LOG = logging.getLogger("scoring-worker")


# --- backend composition -------------------------------------------------------------


@dataclass(frozen=True)
class ScoringBackends:
    """Everything injectable the worker scores with (Protocol instances only).

    ``canonicalizer=None`` selects passthrough mode (fake/CI without media tools):
    no normalization runs, the original files stand in for the canonical ones and
    the packet honestly records ``canonicalization_plan_digest=None``.
    ``vmaf_secondary=None`` means no second model run exists; with
    ``require_secondary_vmaf`` enabled the delta gate then fails closed.
    """

    probe: ProbeBackend
    vmaf_primary: VmafBackend
    vmaf_secondary: VmafBackend | None
    pieapp: PieAppBackend
    perceptual: PerceptualCheckBackend
    canonicalizer: CanonicalizeExecutor | None
    #: Object-removal region metrics (vidaio/scoring_worker/removal_backend.py);
    #: None = track not configured (a removal request then gets an honest 501).
    removal: RemovalMetricsBackend | None = None
    #: Frame-interpolation metrics (vidaio/scoring_worker/interpolation_backend.py);
    #: None = track not configured (an interpolation request then gets an honest 501).
    interpolation: InterpolationMetricsBackend | None = None
    #: Faithful upscaling metrics (vidaio/scoring_worker/upscaling_faithful_backend.py), used for
    #: upscaling requests with ``params["scoring"] == "faithful"``; None = not configured (501).
    upscaling_faithful: UpscalingFaithfulMetricsBackend | None = None
    #: Generative upscaling metrics (vidaio/scoring_worker/upscaling_generative_backend.py),
    #: used for upscaling requests with ``params["scoring"] == "generative"``; None = 501.
    upscaling_generative: UpscalingGenerativeMetricsBackend | None = None
    #: Streaming compression packet measurement (vidaio/scoring_worker/streaming_backend.py),
    #: used for compression requests with ``params["scoring"] == "streaming"``; None = 501.
    streaming: StreamingPacketBackend | None = None
    #: Dubbing: the measurement tool and the voice-track decoder
    #: (vidaio/scoring_worker/dubbing_pipeline.py); None = track not configured (501).
    #: Its runtime has a commitment of its own and is in neither ``versions`` nor
    #: ``runtime_attestation``, so no other track's identity depends on it.
    dubbing: DubbingScoring | None = None
    #: Stamped into every packet (probed once at composition time, spec §08).
    versions: Mapping[str, str] = field(default_factory=dict)
    #: Complete executable-runtime preimage for the ``versions["runtime"]``
    #: commitment. Real scorer/auditor compositions populate it; injected fake
    #: test backends intentionally use the deterministic development identity.
    runtime_attestation: Mapping[str, Any] | None = None


def dubbing_scoring(config: ScoringWorkerConfig) -> DubbingScoring | None:
    """The dubbing pipeline's two parts as this worker's config names them (section
    ``scoring_worker.dubbing``), or ``None`` when the section is absent. The worker and
    the operator's dubbing commands both build it here, so an item is measured at ingest
    under the very runtime, and with the very time limits, it will be scored under."""
    if config.dubbing is None:
        return None
    return DubbingScoring(
        measure=SubprocessDubbingBackend(
            DubbingMeasureSettings(
                python=config.dubbing.python,
                models=config.dubbing.models,
                threads=config.dubbing.threads,
                timeout_seconds=config.dubbing.timeout_seconds,
                timeout_base_seconds=config.dubbing.timeout_base_seconds,
                timeout_per_line=config.dubbing.timeout_per_line,
                timeout_per_clip_second=config.dubbing.timeout_per_clip_second,
            )
        ),
        decoder=FfmpegAudioDecoder(config.ffmpeg_path, timeout=config.subprocess_timeout),
        request_base_seconds=config.dubbing.request_base_seconds,
        ingest_original_max_share=config.dubbing.ingest_original_max_share,
    )


def real_backends(
    config: ScoringWorkerConfig,
    *,
    scoring_config: ScoringConfig | None = None,
    pieapp_device: str | None = None,
) -> ScoringBackends:
    """Compose the subprocess-backed backends (probed versions included).

    PieAPP is real when the optional ``media`` dependencies/model cache exist.
    ``pieapp_device`` is an auditor-only override; normal scorers use the device
    selected by :class:`ScoringWorkerConfig`.

    The required tone/grayscale/chroma gates always run on CPU. PieAPP uses the
    configured scorer device, except that auditors pass the CPU override. Thus
    the shipped composition is complete on an ordinary validator host.
    """
    config.work_dir.mkdir(parents=True, exist_ok=True)
    primary = FfmpegVmafBackend(
        config.ffmpeg_path,
        model=config.vmaf_model_primary,
        work_dir=config.work_dir,
        timeout=config.subprocess_timeout,
    )
    secondary = FfmpegVmafBackend(
        config.ffmpeg_path,
        model=config.vmaf_model_secondary,
        work_dir=config.work_dir,
        timeout=config.subprocess_timeout,
    )
    versions = detect_tool_versions(
        config.ffmpeg_path,
        config.ffprobe_path,
        vmaf_backend=primary,
        timeout=config.subprocess_timeout,
    )
    secondary.version = primary.version  # same libvmaf library, probed once
    scoring_cfg = scoring_config or ScoringConfig()
    selected_device = pieapp_device or config.pieapp_device
    if selected_device == "cpu" and canonical_release_marker_present():
        # This must precede model construction (and therefore every payout
        # tensor operation): ATen capability and oneMKL CBWR are import-time
        # kernel choices, not settings an auditor can repair after the fact.
        # Native developer/test compositions remain explicitly noncanonical.
        initialize_canonical_torch_cpu_runtime()
    pieapp = PieAppTorchBackend(
        device=selected_device, sample_window=scoring_cfg.pieapp_sample_window
    )
    perceptual = CpuPerceptualCheckBackend(config.perceptual_cpu)
    removal_backend = CpuRemovalBackend(config.ffmpeg_path)
    # one LPIPS-VGG network per worker thread, shared by the removal and interpolation tracks
    interpolation_backend = CpuInterpolationBackend(lpips_loader=removal_backend.lpips_net)
    upscaling_faithful_backend = CpuUpscalingFaithfulBackend(lpips_loader=removal_backend.lpips_net)
    upscaling_generative_backend = CpuUpscalingGenerativeBackend(lpips_loader=removal_backend.lpips_net)
    versions = complete_payout_backend_versions(
        versions,
        pieapp=pieapp,
        perceptual=perceptual,
        device=selected_device,
    )
    runtime_attestation = payout_runtime_attestation(
        config, scoring_cfg, backend_versions=versions
    )
    if runtime_attestation["release"].get("marker_verified") is True:
        require_canonical_release_runtime(runtime_attestation)
    versions["runtime"] = runtime_backend_stamp(runtime_attestation)
    dubbing = dubbing_scoring(config)
    if dubbing is not None:
        try:
            # Identify the measurement runtime now (it hashes the model files once), so
            # the first request and the first health check do not wait for it. A tool
            # that cannot be identified leaves the other tracks as they are: dubbing
            # requests then get a typed 501.
            dubbing.runtime_commitment()
        except Exception as exc:  # noqa: BLE001 - reported, never fatal to the worker
            _LOG.warning(
                "the dubbing measurement runtime cannot be identified; dubbing requests "
                "will be refused",
                extra=log_fields(detail=str(exc)[:400]),
            )
    return ScoringBackends(
        probe=FfprobeBackend(config.ffprobe_path, timeout=config.subprocess_timeout),
        vmaf_primary=primary,
        vmaf_secondary=secondary,
        pieapp=pieapp,
        perceptual=perceptual,
        removal=removal_backend,
        interpolation=interpolation_backend,
        upscaling_faithful=upscaling_faithful_backend,
        upscaling_generative=upscaling_generative_backend,
        streaming=FfprobeStreamingBackend(config.ffprobe_path, timeout=config.subprocess_timeout),
        canonicalizer=CanonicalizeExecutor(
            config.ffmpeg_path, timeout=config.subprocess_timeout
        ),
        versions=versions,
        runtime_attestation=runtime_attestation,
        dubbing=dubbing,
    )


# --- scorer identity -----------------------------------------------------------------


def scorer_identity_digest(
    config: ScoringWorkerConfig,
    scoring_config: ScoringConfig,
    *,
    runtime_attestation: Mapping[str, Any] | None = None,
) -> str:
    """sha256 over every configured lever that can change a measured score.

    Built on the packet's own ``scoring_config_digest``
    (:func:`vidaio.scoring.result.config_digest`) plus the worker settings that
    change what is measured and the complete payout-runtime commitment. The
    latter binds the verified release runtime, Linux/amd64 execution policy and
    every native/Python metric backend version. Ports, paths, timeouts and
    concurrency remain excluded because they cannot change a packet.
    """
    attestation = (
        dict(runtime_attestation)
        if runtime_attestation is not None
        else payout_runtime_attestation(config, scoring_config)
    )
    payload = {
        "pipeline_version": SCORING_PIPELINE_VERSION,
        "content_fingerprint_version": CONTENT_FINGERPRINT_VERSION,
        "scoring_config_digest": config_digest(scoring_config),
        "perceptual_checks": config.perceptual_checks,
        "perceptual_cpu": config.perceptual_cpu.model_dump(mode="json"),
        "pieapp_device": config.pieapp_device,
        "vmaf_model_primary": config.vmaf_model_primary,
        "vmaf_model_secondary": config.vmaf_model_secondary,
        "payout_runtime_commitment": runtime_commitment_digest(attestation),
    }
    return sha256_hex(canonical_json_bytes(payload))


def effective_scorer_version(
    config: ScoringWorkerConfig,
    scoring_config: ScoringConfig,
    *,
    runtime_attestation: Mapping[str, Any] | None = None,
) -> str:
    """The version THIS worker stamps: ``<configured name>+<identity digest[:12]>``.

    A caller can never influence it (see :func:`check_scorer_version`), and it
    moves whenever a lever that changes scores moves — so an audit bundle that
    pins a scorer version pins the actual scoring behaviour, not just a label
    somebody typed into a validator config.
    """
    return (
        f"{config.scorer_version}+"
        f"{scorer_identity_digest(config, scoring_config, runtime_attestation=runtime_attestation)[:12]}"
    )


def historical_v16_scorer_version(
    config: ScoringWorkerConfig,
    scoring_config: ScoringConfig,
    *,
    runtime_attestation: Mapping[str, Any] | None = None,
) -> str:
    """The exact predecessor identity, only for authenticated v16 audit history.

    This is not an alternate live worker identity or a configurable bypass.
    Historical readers must first authenticate schema 16 and then require exact
    equality with the archived identity. Freeze pipeline 4 and the old payload
    here; adding current evidence must not relabel historical scored packets.
    """
    attestation = (
        dict(runtime_attestation)
        if runtime_attestation is not None
        else payout_runtime_attestation(config, scoring_config)
    )
    payload = {
        "pipeline_version": 4,
        "scoring_config_digest": config_digest(scoring_config),
        "perceptual_checks": config.perceptual_checks,
        "perceptual_cpu": config.perceptual_cpu.model_dump(mode="json"),
        "pieapp_device": config.pieapp_device,
        "vmaf_model_primary": config.vmaf_model_primary,
        "vmaf_model_secondary": config.vmaf_model_secondary,
        "payout_runtime_commitment": runtime_commitment_digest(attestation),
    }
    return f"{config.scorer_version}+{sha256_hex(canonical_json_bytes(payload))[:12]}"


def check_scorer_version(requested: str | None, effective: str) -> None:
    """Reject (409) a request that asks for a scorer this worker is not.

    Contract (see :mod:`vidaio.services.protocol`): ``scorer_version`` is a
    caller ASSERTION about which scorer it expects, never an instruction. Absent
    or empty means "whatever you are"; equal means agreement; anything else is a
    mismatch that must fail loudly, because the validator will later compare the
    packet's scorer version against its audit bundle and a silent substitution
    would only surface as an unexplained audit failure.
    """
    if requested is None or not requested.strip():
        return
    if requested != effective:
        raise ScoreRejected(
            409,
            {
                "error": "scorer_version_mismatch",
                "requested": requested,
                "scorer_version": effective,
            },
        )


# --- typed request rejection ---------------------------------------------------------


def _param_float(params: Mapping[str, Any], key: str) -> float | None:
    value = params.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ScoreRejected(
            422, {"error": "invalid_param", "param": key, "value": str(value)}
        ) from None


def _param_int(params: Mapping[str, Any], key: str) -> int | None:
    value = _param_float(params, key)
    if value is None:
        return None
    if not value.is_integer():
        raise ScoreRejected(
            422, {"error": "invalid_param", "param": key, "value": str(value)}
        )
    return int(value)


# --- the synchronous scoring pipeline (runs in a thread executor) --------------------


def _score_sync(
    request: ScoreRequest,
    config: ScoringWorkerConfig,
    scoring_config: ScoringConfig,
    backends: ScoringBackends,
    scorer_version: str,
    scope: MediaProcessScope | None = None,
    budget: ScratchBudget | None = None,
) -> ItemScore:
    """The whole scored request, start to finish, on ONE worker thread.

    Runs under `scope`: every subprocess it launches is registered there, so the
    caller can genuinely abort this work (and not merely stop waiting for it).

    Runs under a lease on `budget` too: EVERY byte this request puts on the
    shared volume — the snapshots it copies AND the raw y4m/metric logs it
    generates from them — is reserved before it is written and returned only
    after the scratch directory is gone (note the `with` order — the lease is
    the OUTER context, so it outlives the directory it accounts for).

    Everything the request writes lives under ONE directory, including the temp
    dirs libvmaf makes for its JSON logs (`use_media_scratch` installs it for
    this thread). One directory is what makes the accounting checkable, the
    cleanup total, and the startup sweep sufficient.
    """
    if request.track not in _TRACKS:
        raise ScoreRejected(422, {"error": "unsupported_track", "track": request.track})
    config.work_dir.mkdir(parents=True, exist_ok=True)
    scratch = budget if budget is not None else ScratchBudget(_byte_limits(config))
    if scratch.residual_bytes:
        # Round-4 an internal review: pre-charged startup leftovers are retried on every
        # scored request, BEFORE this request's admission — whatever became
        # deletable (an operator fixed the permissions, a mount came back) is
        # released so those bytes admit work again instead of staying reserved
        # forever.
        released = scratch.retry_residual_sweep()
        if released:
            _LOG.info(
                "a retry sweep reclaimed residual scratch a previous run left"
                " behind; the released bytes are available to admissions again",
                extra=log_fields(
                    released_bytes=released,
                    residual_bytes=scratch.residual_bytes,
                ),
            )
    with (
        use_process_scope(scope),
        scratch.lease() as lease,
        TemporaryDirectory(dir=config.work_dir, prefix=WORK_PREFIX) as tmp,
    ):
        tmp_path = Path(tmp)
        metrics_scratch = tmp_path / "metrics"
        metrics_scratch.mkdir(parents=True, exist_ok=True)
        with use_media_scratch(metrics_scratch):
            # 1) Verify-then-snapshot: from here on the pipeline reads ONLY the
            #    private read-only copies, so no post-verification swap of the
            #    caller-named paths can separate the digest from the measured
            #    bytes.
            try:
                snapshot = snapshot_request_inputs(
                    reference=(request.reference_path, request.reference_digest),
                    miner_input=(
                        request.miner_input_path,
                        request.miner_input_digest,
                    ),
                    output=(request.output_path, request.output_digest),
                    dest_dir=tmp_path / "inputs",
                    # Copying a multi-GB submission is real work; the request's
                    # deadline must reach it, not just the ffmpeg stages.
                    cancelled=None if scope is None else (lambda: scope.cancelled),
                    lease=lease,
                )
            except SnapshotCancelled as exc:
                raise MediaWorkCancelled(str(exc)) from exc
            if scope is not None:
                scope.raise_if_cancelled()
            return _score_in_dir(
                request,
                config,
                scoring_config,
                backends,
                tmp_path,
                snapshot,
                scorer_version,
                lease,
            )


def _byte_limits(config: ScoringWorkerConfig) -> ByteLimits:
    """The configured scratch ceilings (see scoring_worker.inputs)."""
    return ByteLimits(
        max_input_bytes=config.max_input_bytes,
        max_request_bytes=config.max_request_bytes,
        max_request_scratch_bytes=config.max_request_scratch_bytes,
        max_scratch_bytes=config.max_scratch_bytes,
    )


def _score_in_dir(
    request: ScoreRequest,
    config: ScoringWorkerConfig,
    scoring_config: ScoringConfig,
    backends: ScoringBackends,
    tmp: Path,
    snapshot: InputSnapshot,
    scorer_version: str,
    lease: ScratchLease,
) -> ItemScore:
    if request.track == TRACK_DUBBING:
        # Sound, not picture: its own pipeline from the snapshots on (nothing below
        # applies to it, and nothing in it touches another track).
        return score_dubbing_request(
            request,
            scoring=backends.dubbing,
            scoring_config=scoring_config,
            backend_versions=backends.versions,
            tmp=tmp,
            snapshot=snapshot,
            scorer_version=scorer_version,
            lease=lease,
        )
    # Every path below is a private snapshot path — never a caller-named one.
    reference_path = snapshot.reference.path
    output_path = snapshot.output.path
    miner_input_path = snapshot.miner_input.path

    # 2) Probe the originals FIRST. They are the gate facts, and they are also
    #    the only way to know how big this request is about to become: the
    #    canonical y4m size is a function of the probed geometry, so probing
    #    before expanding is what turns "we hope it fits" into a reservation.
    ref_info = backends.probe.probe(reference_path)
    cand_info = backends.probe.probe(output_path)
    input_info = backends.probe.probe(miner_input_path)

    # 3) Canonicalize both sides (identical recipe) — or pass through in fake
    #    mode, which generates nothing and therefore reserves nothing.
    plan_digest_value: str | None = None
    log_run_cap: int | None = None  # per-run metric-log bound; None = unreserved
    if backends.canonicalizer is not None:
        canon_ref = str(tmp / "reference.y4m")
        canon_cand = str(tmp / "candidate.y4m")
        canon_input = str(tmp / "miner-input-for-delta.y4m")
        # VMAF requires equal geometry. Match the calibration probe exactly:
        # Downscale inputs are Lanczos-rescaled to candidate geometry before the
        # two anti-gaming model runs.
        delta_input_info = input_info.model_copy(
            update={"width": cand_info.width, "height": cand_info.height}
        )
        ref_cap, cand_cap, input_cap, log_run_cap = _reserve_expansion(
            lease=lease,
            backends=backends,
            reference=ref_info,
            candidate=cand_info,
            model_delta_input=delta_input_info,
        )
        # A stream that does not state its colour matrix/range is read as the
        # canonical BT.709/tv (untagged_color_fill), never converted from BT.601.
        ref_plan = build_canonicalization_plan(
            reference_path, canon_ref, **untagged_color_fill(ref_info)
        )
        cand_plan = build_canonicalization_plan(
            output_path, canon_cand, **untagged_color_fill(cand_info)
        )
        input_plan = build_canonicalization_plan(
            miner_input_path,
            canon_input,
            **untagged_color_fill(input_info),
            scale_width=(
                cand_info.width
                if (input_info.width, input_info.height)
                != (cand_info.width, cand_info.height)
                else None
            ),
            scale_height=(
                cand_info.height
                if (input_info.width, input_info.height)
                != (cand_info.width, cand_info.height)
                else None
            ),
        )
        _canonicalize(
            backends.canonicalizer,
            ref_plan,
            field="reference",
            output_path=canon_ref,
            max_output_bytes=ref_cap,
            timeout=config.subprocess_timeout,
        )
        _canonicalize(
            backends.canonicalizer,
            cand_plan,
            field="output",
            output_path=canon_cand,
            max_output_bytes=cand_cap,
            timeout=config.subprocess_timeout,
        )
        _canonicalize(
            backends.canonicalizer,
            input_plan,
            field="miner_input",
            output_path=canon_input,
            max_output_bytes=input_cap,
            timeout=config.subprocess_timeout,
        )
        # The projection is an upper bound; hand the surplus back so a
        # concurrent request is shed on what is really on the volume, not on
        # what this one might have needed.
        written = (
            _file_size(canon_ref) + _file_size(canon_cand) + _file_size(canon_input)
        )
        lease.refund_generated(max(0, ref_cap + cand_cap + input_cap - written))
        # The path-independent recipe digest (identical for both sides by
        # construction) — recorded so packets stay byte-stable across hosts.
        plan_digest_value = plan_template_digest(cand_plan, output_path, canon_cand)
        delta_input_plan_digest = plan_template_digest(
            input_plan, miner_input_path, canon_input
        )
    else:
        canon_ref = reference_path
        canon_cand = output_path
        canon_input = miner_input_path
        delta_input_plan_digest = None

    # 4) Probe the canonical files (stream consistency).
    canon_ref_info = backends.probe.probe(canon_ref)
    canon_cand_info = backends.probe.probe(canon_cand)
    canon_input_info = backends.probe.probe(canon_input)
    # This exact candidate Y4M is also passed to the metric backends below.
    # Fake passthrough backends have no canonical stream and must not invent one.
    content_evidence = None
    encoded_size = None
    if backends.canonicalizer is not None:
        scope = current_process_scope()
        try:
            content_evidence = compute_canonical_content(
                canon_cand, cancelled=(lambda: scope.cancelled) if scope else None
            )
        except ContentFingerprintCancelled as exc:
            raise MediaWorkCancelled(str(exc)) from exc
        except ContentFingerprintUnavailable as exc:
            raise ScoreRejected(422, {"error": "canonical_content_unavailable", "detail": str(exc)}) from exc
        if content_evidence.frame_count != canon_cand_info.frame_count:
            raise ScoreRejected(422, {"error": "canonical_content_frame_count_mismatch"})
        encoded_size = Path(output_path).stat().st_size
        if encoded_size != cand_info.byte_size:
            raise ScoreRejected(422, {"error": "canonical_content_encoded_size_mismatch"})
    extra_violations = validate_stream(canon_ref_info, canon_cand_info)
    # libvmaf (and PieAPP) require same-geometry inputs; with mismatched dims the
    # metrics are unmeasurable and the gates fail closed on the missing values.
    dims_match = not any(
        v.code == ReasonCode.STREAM_DIMENSIONS_MISMATCH for v in extra_violations
    )
    delta_dims_match = (
        canon_input_info.width,
        canon_input_info.height,
    ) == (canon_cand_info.width, canon_cand_info.height)

    # 5) Metrics per track.
    params = request.params
    # Competition upscaling is scored "faithful" (vidaio/scoring/upscaling_faithful.py): the
    # output against the sealed original, credited over a Lanczos upscale of the served input.
    # Every other upscaling request keeps the PieAPP/VMAF formula.
    upscaling_faithful = request.track == TRACK_UPSCALING and str(params.get("scoring", "")) == "faithful"
    # Generative competition upscaling (vidaio/scoring/upscaling_generative.py): perceptual,
    # temporal and capped no-reference metrics vs the sealed original, gated by low-resolution
    # consistency with the served input and colour fidelity.
    upscaling_generative = (
        request.track == TRACK_UPSCALING and str(params.get("scoring", "")) == "generative"
    )
    reference_scored = upscaling_faithful or upscaling_generative
    pieapp_value: float | None = None
    start_frame: int | None = None
    if request.track == TRACK_UPSCALING and dims_match and not reference_scored:
        window = usable_frames(
            canon_ref_info.frame_count, scoring_config.pieapp_sample_window
        )
        if window >= 1:
            # Derived from the HELD-OUT reference digest (the miner never sees the
            # upscaling reference), so it is verifier-recomputable but not
            # miner-predictable; zero scoring-time randomness (spec §08).
            start_frame = derive_pieapp_start_frame(
                snapshot.reference.digest, request.challenge_id, window
            )
            pieapp_value = backends.pieapp.compute(
                canon_ref, canon_cand, start_frame=start_frame
            )
    if request.track == TRACK_UPSCALING and pieapp_value is None and not reference_scored:
        extra_violations = extra_violations + [
            ValidityViolation(
                code=ReasonCode.METRIC_MISSING,
                detail="PieAPP was not measured (unusable stream geometry)",
            )
        ]

    vmaf_primary: float | None = None
    vmaf_delta_primary: float | None = None
    vmaf_delta_secondary: float | None = None
    if dims_match and request.track not in (TRACK_REMOVAL, TRACK_INTERPOLATION) and not reference_scored:
        # Round-4 an internal review: each VMAF run's JSON log is hard-bounded to the
        # per-run share of the metric-log reservation taken above — the same
        # watchdog that bounds a canonicalization kills the run past it. Blown
        # here means the reservation was genuinely too small for this request
        # (a wider model, an unprojected frame surplus): the deterministic 413
        # every retry would also get, never an unaccounted write.
        try:
            with use_metric_log_limit(log_run_cap):
                vmaf_primary = backends.vmaf_primary.compute(canon_ref, canon_cand)
                input_basis = delta_dims_match or backends.canonicalizer is None
                if input_basis and (
                    backends.vmaf_secondary is not None
                    or (
                        request.track == TRACK_COMPRESSION
                        and scoring_config.compression_vmaf_basis == "miner_input"
                    )
                ):
                    # The gate asks what the MINER added, not what the challenge
                    # DAG added. Both anti-gaming models therefore use miner input.
                    # With compression_vmaf_basis="miner_input" this primary run is
                    # also the scored quality term, so it is measured even when no
                    # secondary model is configured.
                    vmaf_delta_primary = backends.vmaf_primary.compute(
                        canon_input, canon_cand
                    )
                if input_basis and backends.vmaf_secondary is not None:
                    vmaf_delta_secondary = backends.vmaf_secondary.compute(
                        canon_input, canon_cand
                    )
        except MetricLogTooLarge as exc:
            raise ScoreRejected(
                413,
                {
                    "error": "metric_log_too_large",
                    "reserved_bytes": exc.limit_bytes,
                    "observed_bytes": exc.observed_bytes,
                    "detail": (
                        "a metric run's JSON log exceeded the scratch reserved "
                        "for it from the projected frame count"
                    ),
                },
            ) from exc

    # 5b) Source-proximity residuals (compression only). Both are pure functions of
    #     the three canonical streams already on disk: the luma residual reuses the
    #     two VMAF runs above, the chroma residual is one exact plane-PSNR pass.
    #     They decide nothing here — the population-relative verdict happens at
    #     round composition — but every packet publishes them so the decision is
    #     recomputable by anyone from the released evidence.
    vmaf_residual: float | None = None
    chroma: ChromaResidual | None = None
    if (
        request.track == TRACK_COMPRESSION
        and backends.canonicalizer is not None
        and dims_match
        and delta_dims_match
        and vmaf_primary is not None
        and vmaf_delta_primary is not None
    ):
        vmaf_residual = vmaf_primary - vmaf_delta_primary
        scope = current_process_scope()
        try:
            chroma = chroma_residual(
                canon_cand,
                canon_ref,
                canon_input,
                cancelled=(lambda: scope.cancelled) if scope else None,
            )
        except PlanePsnrError as exc:
            if scope is not None and scope.cancelled:
                raise MediaWorkCancelled(str(exc)) from exc
            raise ScoreRejected(
                422, {"error": "chroma_residual_unavailable", "detail": str(exc)}
            ) from exc

    # 5c) Scored quality basis (compression). "miner_input" scores and floors the
    #     VMAF the miner can measure itself (the anti-gaming primary run); the
    #     pristine-basis value stays published as vmaf_pristine for audit and for
    #     the source-proximity residual above. Upscaling is always pristine based
    #     (its input has a different geometry).
    vmaf_basis = "pristine"
    vmaf_scored = vmaf_primary
    if (
        request.track == TRACK_COMPRESSION
        and scoring_config.compression_vmaf_basis == "miner_input"
    ):
        vmaf_basis = "miner_input"
        vmaf_scored = vmaf_delta_primary  # None -> VmafFloorGate fails closed

    # 5d) Object removal: region metrics vs the sealed reference, the free-fill floor,
    #     and the outside-mask identity check (vidaio/scoring/removal.py).
    removal_measurement = None
    if request.track == TRACK_REMOVAL and dims_match:
        # (a candidate whose geometry differs from the reference already carries
        # STREAM_DIMENSIONS_MISMATCH and is zeroed by the gates; measuring it would
        # only raise inside the metrics — and an unhandled 500 is non-punitive)
        if backends.removal is None:
            raise NotConfiguredError("removal metrics backend is not configured")
        mask_index = _param_int(params, "mask_stream_index")
        lpips_stride = max(1, int(scoring_config.removal_lpips_stride))
        # Which masked frames LPIPS samples is derived from the HELD-OUT reference
        # digest (verifier-recomputable, not miner-predictable), like PieAPP's window.
        lpips_offset = (
            derive_pieapp_start_frame(snapshot.reference.digest, request.challenge_id, lpips_stride)
            if lpips_stride > 1
            else 0
        )
        scope = current_process_scope()
        # The free-fill floor is one more y4m of the served input's size on scratch;
        # reserve it like every other generated byte and hand it back afterwards.
        floor_bytes = _file_size(canon_input) if backends.canonicalizer is not None else 0
        if floor_bytes:
            lease.reserve_generated(kind="removal_floor", nbytes=floor_bytes)
        try:
            removal_measurement = backends.removal.measure(
                canonical_reference=canon_ref,
                canonical_candidate=canon_cand,
                canonical_input=canon_input,
                served_input_path=miner_input_path,
                mask_stream_index=1 if mask_index is None else mask_index,
                config=scoring_config,
                lpips_offset=lpips_offset,
                cancelled=(lambda: scope.cancelled) if scope else None,
            )
        except RemovalCancelled as exc:
            raise MediaWorkCancelled(str(exc)) from exc
        except RemovalInputError as exc:
            # validator-side: reference / served input / mask unusable — not the
            # miner's doing, so refuse (the authority skips the item, never a zero)
            raise ScoreRejected(
                422, {"error": "removal_input_unmeasurable", "detail": str(exc)[:300]}
            ) from exc
        except RemovalMeasurementError as exc:
            extra_violations = [
                *extra_violations,
                ValidityViolation(code=ReasonCode.METRIC_MISSING, detail=str(exc)[:300]),
            ]
        finally:
            if floor_bytes:
                lease.refund_generated(floor_bytes)
        if removal_measurement is not None:
            if removal_measurement.outside_change > scoring_config.removal_outside_tolerance:
                extra_violations = [
                    *extra_violations,
                    ValidityViolation(
                        code=ReasonCode.OUTSIDE_REGION_MODIFIED,
                        detail=(
                            f"max per-frame mean abs change outside the mask "
                            f"{removal_measurement.outside_change:.3f} > "
                            f"{scoring_config.removal_outside_tolerance}"
                        ),
                    ),
                ]

    # 5e) Frame interpolation: the inserted frames vs the sealed reference, the hold/blend
    #     floor, and the kept-frame identity check (vidaio/scoring/interpolation.py).
    interpolation_measurement = None
    if request.track == TRACK_INTERPOLATION and dims_match:
        # (geometry or frame-count mismatches already carry their violation and are zeroed
        # by the gates; measuring them would only raise inside the metrics)
        if backends.interpolation is None:
            raise NotConfiguredError("interpolation metrics backend is not configured")
        frame_factor = _param_int(params, "frame_factor")
        if frame_factor not in (None, INTERPOLATION_FRAME_FACTOR):
            raise ScoreRejected(
                422,
                {
                    "error": "interpolation_frame_factor_unsupported",
                    "detail": f"frame_factor {frame_factor} (supported: {INTERPOLATION_FRAME_FACTOR})",
                },
            )
        lpips_stride = max(1, int(scoring_config.interpolation_lpips_stride))
        # Which inserted frames LPIPS samples is derived from the HELD-OUT reference
        # digest (verifier-recomputable, not miner-predictable), like removal's sample.
        lpips_offset = (
            derive_pieapp_start_frame(snapshot.reference.digest, request.challenge_id, lpips_stride)
            if lpips_stride > 1
            else 0
        )
        frame_count_ok = not any(
            v.code == ReasonCode.FRAME_COUNT_MISMATCH for v in extra_violations
        )
        scope = current_process_scope()
        if frame_count_ok:
            try:
                interpolation_measurement = backends.interpolation.measure(
                    canonical_reference=canon_ref,
                    canonical_candidate=canon_cand,
                    canonical_input=canon_input,
                    config=scoring_config,
                    lpips_offset=lpips_offset,
                    cancelled=(lambda: scope.cancelled) if scope else None,
                    # the floor depends only on the verified reference + served input
                    floor_key=(snapshot.reference.digest, snapshot.miner_input.digest),
                )
            except InterpolationCancelled as exc:
                raise MediaWorkCancelled(str(exc)) from exc
            except InterpolationInputError as exc:
                # validator-side: reference / served input unusable — not the miner's
                # doing, so refuse (the authority skips the item, never a zero)
                raise ScoreRejected(
                    422, {"error": "interpolation_input_unmeasurable", "detail": str(exc)[:300]}
                ) from exc
            except InterpolationMeasurementError as exc:
                extra_violations = [
                    *extra_violations,
                    ValidityViolation(code=ReasonCode.METRIC_MISSING, detail=str(exc)[:300]),
                ]
        if (
            interpolation_measurement is not None
            and interpolation_measurement.kept_change
            > scoring_config.interpolation_kept_tolerance
        ):
            extra_violations = [
                *extra_violations,
                ValidityViolation(
                    code=ReasonCode.KEPT_FRAMES_MODIFIED,
                    detail=(
                        f"max per-frame mean abs change of the input frames "
                        f"{interpolation_measurement.kept_change:.3f} > "
                        f"{scoring_config.interpolation_kept_tolerance}"
                    ),
                ),
            ]

    # 5f) Faithful upscaling: every output frame vs the sealed original, and the Lanczos floor
    #     (the canonical served input, already Lanczos-upscaled to the candidate geometry).
    faithful_measurement = None
    faithful_factor: int | None = None
    if upscaling_faithful:
        faithful_factor = _param_int(params, "upscale_factor")
        if faithful_factor not in UPSCALING_FAITHFUL_FACTORS:
            raise ScoreRejected(
                422,
                {
                    "error": "upscaling_factor_unsupported",
                    "detail": f"upscale_factor {faithful_factor} (supported: {list(UPSCALING_FAITHFUL_FACTORS)})",
                },
            )
    if upscaling_faithful and dims_match:
        if backends.upscaling_faithful is None:
            raise NotConfiguredError("faithful upscaling metrics backend is not configured")
        lpips_stride = max(1, int(scoring_config.upscaling_faithful_lpips_stride))
        # which frames LPIPS samples is derived from the HELD-OUT reference digest
        lpips_offset = (
            derive_pieapp_start_frame(snapshot.reference.digest, request.challenge_id, lpips_stride)
            if lpips_stride > 1
            else 0
        )
        frame_count_ok = not any(
            v.code == ReasonCode.FRAME_COUNT_MISMATCH for v in extra_violations
        )
        scope = current_process_scope()
        if frame_count_ok:
            try:
                faithful_measurement = backends.upscaling_faithful.measure(
                    canonical_reference=canon_ref,
                    canonical_candidate=canon_cand,
                    canonical_upscaled_input=canon_input,
                    config=scoring_config,
                    lpips_offset=lpips_offset,
                    cancelled=(lambda: scope.cancelled) if scope else None,
                    # the floor depends only on the verified original + served input
                    floor_key=(snapshot.reference.digest, snapshot.miner_input.digest),
                )
            except UpscalingFaithfulCancelled as exc:
                raise MediaWorkCancelled(str(exc)) from exc
            except UpscalingFaithfulInputError as exc:
                # validator-side: original / served input unusable — refuse, never a zero
                raise ScoreRejected(
                    422, {"error": "upscaling_input_unmeasurable", "detail": str(exc)[:300]}
                ) from exc
            except UpscalingFaithfulMeasurementError as exc:
                extra_violations = [
                    *extra_violations,
                    ValidityViolation(code=ReasonCode.METRIC_MISSING, detail=str(exc)[:300]),
                ]

    # 5f') Generative upscaling: the candidate against the sealed original and the served input
    #      at its own geometry (low-resolution consistency), optionally after a delivery encode.
    generative_measurement = None
    generative_factor: int | None = None
    if upscaling_generative:
        generative_factor = _param_int(params, "upscale_factor")
        if generative_factor not in UPSCALING_GENERATIVE_FACTORS:
            raise ScoreRejected(
                422,
                {
                    "error": "upscaling_factor_unsupported",
                    "detail": f"upscale_factor {generative_factor} (supported: {list(UPSCALING_GENERATIVE_FACTORS)})",
                },
            )
    if upscaling_generative and dims_match:
        if backends.upscaling_generative is None:
            raise NotConfiguredError("generative upscaling metrics backend is not configured")
        frame_count_ok = not any(
            v.code == ReasonCode.FRAME_COUNT_MISMATCH for v in extra_violations
        )
        if frame_count_ok:
            generative_measurement, generative_violation = _measure_generative(
                backends=backends,
                config=config,
                scoring_config=scoring_config,
                lease=lease,
                tmp=tmp,
                snapshot=snapshot,
                request=request,
                canon_ref=canon_ref,
                canon_cand=canon_cand,
                reference_frames=canon_ref_info.frame_count,
                input_info=input_info,
                miner_input_path=miner_input_path,
            )
            if generative_violation is not None:
                extra_violations = [*extra_violations, generative_violation]
            if generative_measurement is not None:
                extra_violations = [
                    *extra_violations,
                    *upscaling_generative_violations(
                        lowres_psnr_db=generative_measurement.metrics.lowres_psnr_db,
                        color_delta_e=generative_measurement.metrics.color_delta_e,
                        config=scoring_config,
                    ),
                ]

    # 5g) Streaming compression: the candidate's packets against the clip's bitrate budget
    #     and the delivery rules (vidaio/scoring/streaming.py). The budget comes from the
    #     reference's own geometry and frame rate under the anchored rule.
    streaming = request.track == TRACK_COMPRESSION and str(params.get("scoring", "")) == "streaming"
    streaming_measurement = None
    streaming_target: float | None = None
    if streaming:
        if backends.streaming is None:
            raise NotConfiguredError("streaming packet backend is not configured")
        try:
            rules = StreamingRules(
                bits_per_pixel=_param_float(params, "bits_per_pixel"),
                max_keyframe_interval_seconds=_param_float(params, "max_keyframe_interval_s"),
                peak_ratio=_param_float(params, "peak_ratio"),
                peak_window_seconds=_param_float(params, "peak_window_s"),
            )
        except ValueError as exc:
            raise ScoreRejected(
                422, {"error": "streaming_rules_invalid", "detail": str(exc)[:300]}
            ) from exc
        fps, frames = canon_ref_info.fps, canon_ref_info.frame_count
        try:
            streaming_target = streaming_target_kbps(
                width=canon_ref_info.width, height=canon_ref_info.height, fps=fps,
                bits_per_pixel=rules.bits_per_pixel,
            )
        except ValueError as exc:
            # validator-side: the sealed reference has no usable timing — refuse, never a zero
            raise ScoreRejected(422, {"error": "streaming_reference_unmeasurable", "detail": str(exc)}) from exc
        try:
            streaming_measurement = backends.streaming.measure(
                output_path, fps=fps, frames=frames, peak_window_seconds=rules.peak_window_seconds
            )
        except StreamingMeasurementError as exc:
            extra_violations = [
                *extra_violations,
                ValidityViolation(code=ReasonCode.METRIC_MISSING, detail=str(exc)[:300]),
            ]
        else:
            extra_violations = [
                *extra_violations,
                *streaming_violations(
                    streaming_measurement, target_kbps=streaming_target, rules=rules, fps=fps,
                    config=scoring_config,
                ),
            ]

    # 6) Gates, then composition (gates-first zeroing lives in compose_item_score).
    #    perceptual_checks="skip" swaps the three backend-driven perceptual gates
    #    for auditable GateSkip records (config.py); "required" runs them for real
    #    and lets an unconfigured backend raise its honest 501.
    gate_pipeline = (
        default_pipeline(backends.perceptual)
        if config.perceptual_checks == "required"
        else pipeline_without_perceptual_checks(
            reason='check disabled by scoring_worker.perceptual_checks="skip"'
        )
    )
    ctx = GateContext(
        track=request.track,
        config=scoring_config,
        reference_info=ref_info,
        candidate_info=cand_info,
        reference_path=canon_ref,
        candidate_path=canon_cand,
        input_info=input_info,
        input_path=canon_input,
        vmaf_primary=vmaf_scored,
        vmaf_secondary=vmaf_delta_secondary,
        vmaf_delta_primary=vmaf_delta_primary,
        vmaf_delta_secondary=vmaf_delta_secondary,
        upscale_factor=_param_int(params, "upscale_factor"),
        extra_violations=extra_violations,
        upscaling_faithful=upscaling_faithful,
        upscaling_generative=upscaling_generative,
        streaming=streaming,
    )
    passed, violations = gate_pipeline.run(ctx)

    breakdown = None
    metrics: dict[str, float | int | str | None] = {
        "vmaf": vmaf_scored,
        "vmaf_basis": vmaf_basis,
        "vmaf_pristine": vmaf_primary,
        "vmaf_secondary": vmaf_delta_secondary,
        "vmaf_model_delta_primary": vmaf_delta_primary,
        "vmaf_model_delta_basis": "miner_input",
        "vmaf_model_delta_input_plan_digest": delta_input_plan_digest,
        "perceptual_gate_basis": "miner_input",
        "perceptual_gate_input_plan_digest": delta_input_plan_digest,
        "vmaf_model_delta": (
            abs(vmaf_delta_primary - vmaf_delta_secondary)
            if vmaf_delta_primary is not None and vmaf_delta_secondary is not None
            else None
        ),
        "candidate_bytes": cand_info.byte_size,
        "reference_bytes": input_info.byte_size,
        "perceptual_config_digest": config.perceptual_cpu.digest(),
    }
    for gate_name, result in sorted(ctx.perceptual_results.items()):
        metrics[f"{gate_name}_measure"] = result.measure
        metrics[f"{gate_name}_passed"] = "true" if result.passed else "false"
    if vmaf_residual is not None and chroma is not None:
        metrics["vmaf_residual"] = vmaf_residual
        metrics["psnr_uv_reference"] = chroma.psnr_uv_reference
        metrics["psnr_uv_input"] = chroma.psnr_uv_input
        metrics["chroma_residual"] = chroma.residual
        metrics["source_proximity_basis"] = "pristine_minus_miner_input"
    if streaming and vmaf_scored is not None and streaming_measurement is not None:
        breakdown = score_streaming(
            vmaf=vmaf_scored,
            measurement=streaming_measurement,
            target_kbps=streaming_target,
            config=scoring_config,
        )
        metrics.update(
            {
                "stream_target_kbps": streaming_target,
                "stream_avg_kbps": streaming_measurement.avg_kbps,
                "stream_peak_kbps": streaming_measurement.peak_kbps,
                "stream_max_keyframe_interval_s": streaming_measurement.max_keyframe_interval_seconds,
                "stream_keyframes": streaming_measurement.keyframes,
                "final_score": breakdown.final,
            }
        )
    elif (
        request.track == TRACK_COMPRESSION
        and not streaming
        and vmaf_scored is not None
        and input_info.byte_size > 0
    ):
        breakdown = score_compression(
            candidate_bytes=cand_info.byte_size,
            reference_bytes=input_info.byte_size,
            vmaf=vmaf_scored,
            config=scoring_config,
            vmaf_threshold=_param_float(params, "vmaf_threshold"),
        )
        metrics["compression_rate"] = breakdown.compression_rate
        metrics["final_score"] = breakdown.final
    elif request.track == TRACK_REMOVAL and removal_measurement is not None:
        breakdown = score_removal(
            metrics=removal_measurement.metrics,
            floor=removal_measurement.floor,
            warp_error_reference=removal_measurement.warp_error_reference,
            config=scoring_config,
        )
        metrics.update(
            {
                "region_psnr_db": breakdown.psnr_db,
                "region_ssim": breakdown.ssim,
                "region_lpips_vgg": breakdown.lpips_vgg,
                "region_warp_error": breakdown.warp_error,
                "region_warp_error_reference": breakdown.warp_error_reference,
                "region_floor_psnr_db": breakdown.floor_psnr_db,
                "region_floor_lpips_vgg": breakdown.floor_lpips_vgg,
                # the two zero-rule decision facts, published so an auditor sees the
                # same measured-vs-limit pair (recompute.py boundary hysteresis)
                "region_psnr_margin_db": breakdown.psnr_db - breakdown.floor_psnr_db,
                "region_warp_cap": breakdown.warp_cap,
                "region_outside_change": removal_measurement.outside_change,
                "mask_fraction": removal_measurement.mask_fraction,
                "mask_frames": removal_measurement.mask_frames,
                "lpips_offset": removal_measurement.lpips_offset,
                "final_score": breakdown.final,
            }
        )
        if breakdown.zero_reason:
            metrics["removal_zero_reason"] = breakdown.zero_reason
    elif request.track == TRACK_INTERPOLATION and interpolation_measurement is not None:
        measured = interpolation_measurement
        breakdown = score_interpolation(
            metrics=measured.metrics, floor=measured.floor, config=scoring_config
        )
        metrics.update(
            {
                "interp_psnr_db": breakdown.psnr_db,
                "interp_ssim": breakdown.ssim,
                "interp_lpips_vgg": breakdown.lpips_vgg,
                "interp_floor_psnr_db": breakdown.floor_psnr_db,
                "interp_floor_ssim": breakdown.floor_ssim,
                "interp_floor_lpips_vgg": breakdown.floor_lpips_vgg,
                "interp_hold_psnr_db": measured.hold.psnr_db,
                "interp_hold_ssim": measured.hold.ssim,
                "interp_hold_lpips_vgg": measured.hold.lpips_vgg,
                "interp_blend_psnr_db": measured.blend.psnr_db,
                "interp_blend_ssim": measured.blend.ssim,
                "interp_blend_lpips_vgg": measured.blend.lpips_vgg,
                "interp_kept_change": measured.kept_change,
                "interp_inserted_frames": breakdown.inserted_frames,
                "interp_input_frames": measured.input_frames,
                "lpips_offset": measured.lpips_offset,
                "final_score": breakdown.final,
            }
        )
    elif upscaling_faithful and faithful_measurement is not None and faithful_factor is not None:
        measured = faithful_measurement
        breakdown = score_upscaling_faithful(
            metrics=measured.metrics, floor=measured.floor, upscale_factor=faithful_factor, config=scoring_config
        )
        metrics.update(
            {
                "upscale_psnr_db": breakdown.psnr_db,
                "upscale_ssim": breakdown.ssim,
                "upscale_lpips_vgg": breakdown.lpips_vgg,
                "upscale_floor_psnr_db": breakdown.floor_psnr_db,
                "upscale_floor_ssim": breakdown.floor_ssim,
                "upscale_floor_lpips_vgg": breakdown.floor_lpips_vgg,
                "upscale_frames": breakdown.frames,
                "upscale_factor": breakdown.upscale_factor,
                "lpips_offset": measured.lpips_offset,
                "final_score": breakdown.final,
            }
        )
    elif upscaling_generative and generative_measurement is not None and generative_factor is not None:
        measured_g = generative_measurement.metrics
        breakdown = score_upscaling_generative(
            metrics=measured_g, upscale_factor=generative_factor, config=scoring_config
        )
        metrics.update(
            {
                "gen_dists": breakdown.dists,
                "gen_lpips_vgg": breakdown.lpips_vgg,
                "gen_warp_error": breakdown.warp_error,
                "gen_warp_error_reference": breakdown.warp_error_reference,
                "gen_nr": breakdown.nr,
                "gen_nr_reference": breakdown.nr_reference,
                "gen_lowres_psnr_db": breakdown.lowres_psnr_db,
                "gen_color_delta_e": breakdown.color_delta_e,
                "gen_s_fr": breakdown.s_fr,
                "gen_s_temporal": breakdown.s_temporal,
                "gen_s_nr": breakdown.s_nr,
                "upscale_frames": breakdown.frames,
                "upscale_factor": breakdown.upscale_factor,
                "fr_frames": breakdown.fr_frames,
                "fr_offset": generative_measurement.fr_offset,
                "delivery_encode": (
                    f"x264-crf{scoring_config.upscaling_generative_delivery_crf}"
                    if scoring_config.upscaling_generative_delivery_encode
                    else "none"
                ),
                "final_score": breakdown.final,
            }
        )
    elif request.track == TRACK_UPSCALING and pieapp_value is not None and not reference_scored:
        content_length = _param_float(params, "content_length")
        if content_length is None:
            content_length = canon_ref_info.duration
        breakdown = score_upscaling(
            pieapp=pieapp_value, content_length=content_length, config=scoring_config
        )
        metrics["pieapp"] = pieapp_value
        metrics["content_length"] = content_length
        metrics["final_score"] = breakdown.final

    return compose_item_score(
        item_id=request.item_id,
        challenge_id=request.challenge_id,
        track=request.track,
        gate_passed=passed,
        violations=violations,
        skips=ctx.skips,
        breakdown=breakdown,
        config=scoring_config,
        miner_hotkey=request.miner_hotkey,
        # The digest of the bytes that were MEASURED (the private copy), which
        # by construction equals the digest the request claimed. Never re-read
        # from the caller-named path.
        content_digest=snapshot.output.digest,
        canonical_content_digest=(content_evidence.canonical_content_digest if content_evidence else None),
        content_fingerprint=(content_evidence.content_fingerprint if content_evidence else None),
        encoded_size=encoded_size,
        metrics=metrics,
        backend_versions=dict(backends.versions),
        canonicalization_plan_digest=plan_digest_value,
        pieapp_start_frame=start_frame,
        # THIS worker's version — never the caller's (see check_scorer_version).
        scorer_version=scorer_version,
    )


# --- generative upscaling ------------------------------------------------------------


def _measure_generative(
    *,
    backends: ScoringBackends,
    config: ScoringWorkerConfig,
    scoring_config: ScoringConfig,
    lease: ScratchLease,
    tmp: Path,
    snapshot: InputSnapshot,
    request: ScoreRequest,
    canon_ref: str,
    canon_cand: str,
    reference_frames: int,
    input_info: MediaInfo,
    miner_input_path: str,
) -> tuple[Any, ValidityViolation | None]:
    """Measure one generative upscaling candidate.

    Needs the served input at its OWN geometry (the shared canonical input is
    Lanczos-upscaled to the candidate's), so it is canonicalized once more without a
    rescale; with ``upscaling_generative_delivery_encode`` the canonical candidate is
    first passed through a light x264 encode and decoded again. Both extra files are
    reserved on the scratch lease like every other generated byte. Returns the
    measurement (or None) and a candidate-side violation (or None)."""
    assert backends.upscaling_generative is not None
    scope = current_process_scope()
    cancelled = (lambda: scope.cancelled) if scope else None
    reserved = 0
    try:
        if backends.canonicalizer is not None:
            native_input = str(tmp / "miner-input-native.y4m")
            native_cap = projected_canonical_bytes("miner_input", input_info)
            lease.reserve_generated(kind="generative_native_input", nbytes=native_cap)
            reserved += native_cap
            _canonicalize(
                backends.canonicalizer,
                build_canonicalization_plan(
                    miner_input_path, native_input, **untagged_color_fill(input_info)
                ),
                field="miner_input",
                output_path=native_input,
                max_output_bytes=native_cap,
                timeout=config.subprocess_timeout,
            )
        else:
            native_input = miner_input_path
        measured_candidate = canon_cand
        if scoring_config.upscaling_generative_delivery_encode and backends.canonicalizer is not None:
            delivered = str(tmp / "candidate-delivery.y4m")
            encoded = str(tmp / "candidate-delivery.mkv")
            cand_bytes = _file_size(canon_cand)
            # the encode (<= the raw y4m) plus its decoded y4m (header may differ slightly)
            delivery_bytes = 2 * cand_bytes + 4096
            lease.reserve_generated(kind="generative_delivery_encode", nbytes=delivery_bytes)
            reserved += delivery_bytes
            _delivery_encode(
                config.ffmpeg_path,
                canon_cand,
                encoded,
                delivered,
                crf=scoring_config.upscaling_generative_delivery_crf,
                max_bytes=cand_bytes,
                # one-thread x264 of a 10 s 1080p60 clip takes minutes, more than the
                # per-ffmpeg budget; the whole request stays bounded by request_timeout
                timeout=max(config.subprocess_timeout, config.request_timeout / 3),
            )
            measured_candidate = delivered
        count = scoring_config.upscaling_generative_fr_frames
        stride = fr_sampling_stride(max(1, reference_frames), count)
        # which full frames are sampled is derived from the HELD-OUT reference digest
        fr_offset = (
            derive_pieapp_start_frame(snapshot.reference.digest, request.challenge_id, stride)
            if stride > 1
            else 0
        )
        try:
            return (
                backends.upscaling_generative.measure(
                    canonical_reference=canon_ref,
                    canonical_candidate=measured_candidate,
                    canonical_served_input=native_input,
                    config=scoring_config,
                    fr_offset=fr_offset,
                    cancelled=cancelled,
                    # the reference-side values depend only on the verified original + input
                    reference_key=(snapshot.reference.digest, snapshot.miner_input.digest),
                ),
                None,
            )
        except UpscalingGenerativeCancelled as exc:
            raise MediaWorkCancelled(str(exc)) from exc
        except UpscalingGenerativeInputError as exc:
            # validator-side: original / served input unusable — refuse, never a zero
            raise ScoreRejected(
                422, {"error": "upscaling_input_unmeasurable", "detail": str(exc)[:300]}
            ) from exc
        except UpscalingGenerativeMeasurementError as exc:
            return None, ValidityViolation(code=ReasonCode.METRIC_MISSING, detail=str(exc)[:300])
    finally:
        if reserved:
            lease.refund_generated(reserved)


def _delivery_encode(
    ffmpeg_path: str,
    source_y4m: str,
    encoded_path: str,
    decoded_y4m: str,
    *,
    crf: int,
    max_bytes: int,
    timeout: float,
) -> None:
    """x264 at ``crf`` on one thread (deterministic), then decoded back to 8-bit 4:2:0 y4m."""
    try:
        _run_media_tool(
            [
                ffmpeg_path, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                *UNTRUSTED_INPUT_ARGS, "-i", source_y4m,
                "-map", "0:v:0", "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)),
                "-pix_fmt", "yuv420p", "-threads", "1", "-x264-params", "threads=1:lookahead-threads=1",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                "-color_range", "tv", "-f", "matroska", encoded_path,
            ],
            timeout=timeout,
            output_limit=(encoded_path, max_bytes),
        )
        _run_media_tool(
            [
                ffmpeg_path, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-threads", "1",
                *UNTRUSTED_INPUT_ARGS, "-i", encoded_path,
                "-map", "0:v:0", "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", decoded_y4m,
            ],
            timeout=timeout,
            output_limit=(decoded_y4m, max_bytes + 4096),
        )
    except MediaToolError as exc:  # timeouts and oversize included; cancellation propagates
        raise ScoreRejected(
            422, {"error": "delivery_encode_failed", "detail": str(exc)[:300]}
        ) from exc
    finally:
        _remove_partial(encoded_path)


# --- the expansion budget ------------------------------------------------------------
#
# Everything above the input caps happens here. The input caps bound the ENCODED
# artifacts a caller names; scoring measures the DECODED ones, and decoding is an
# amplifier a miner controls. A 30 MB ten-minute 4K clip is inside every input
# cap and decodes to ~450 GB of y4m — twice, once per side. So the expansion is
# projected from the probe, reserved against the same worker-wide budget the
# snapshots use, and then bounded again while it actually runs.


def _reserve_expansion(
    *,
    lease: ScratchLease,
    backends: ScoringBackends,
    reference: MediaInfo,
    candidate: MediaInfo,
    model_delta_input: MediaInfo,
) -> tuple[int, int, int, int]:
    """Reserve the scratch canonicalization + metric logs will need.

    Returns ``(ref_cap, cand_cap, input_cap, log_run_cap)``: hard output
    bounds for all three canonicalizations plus the per-run metric log bound.
    held to (an internal review — the log reservation is enforced, not just
    taken; ``runs x log_run_cap`` is exactly the log share reserved below).

    Refuses BEFORE ffmpeg starts, with the typed error that fits (see
    :meth:`~vidaio.scoring_worker.inputs.ScratchLease.reserve_generated`): 413
    when the projection cannot fit in one request's allowance no matter how
    empty the worker is, 503 + Retry-After when it merely does not fit right
    now. Either way not one byte of y4m has been written.

    Reserved as ONE claim covering both sides plus the logs, because a partial
    reservation is not a reservation: taking the reference's share and then
    failing on the candidate's would let a request that can never complete hold
    the volume against requests that could.
    """
    ref_cap = projected_canonical_bytes("reference", reference)
    cand_cap = projected_canonical_bytes("output", candidate)
    input_cap = projected_canonical_bytes("miner_input", model_delta_input)
    # quality vs pristine (1), plus both model-delta runs vs miner input (2).
    vmaf_runs = 1 if backends.vmaf_secondary is None else 3
    frames = max(
        projected_frame_count(reference),
        projected_frame_count(candidate),
        projected_frame_count(model_delta_input),
    )
    log_run_cap = projected_metric_log_bytes(frames=frames, runs=1)
    log_cap = projected_metric_log_bytes(frames=frames, runs=vmaf_runs)
    lease.reserve_generated(
        kind="canonicalization",
        nbytes=ref_cap + cand_cap + input_cap + log_cap,
        reference_y4m_bytes=ref_cap,
        candidate_y4m_bytes=cand_cap,
        model_delta_input_y4m_bytes=input_cap,
        metric_log_bytes=log_cap,
    )
    return ref_cap, cand_cap, input_cap, log_run_cap


def _canonicalize(
    canonicalizer: CanonicalizeExecutor,
    plan: list[str],
    *,
    field: str,
    output_path: str,
    max_output_bytes: int,
    timeout: float,
) -> None:
    """Run one canonicalization plan under a HARD output bound.

    The projection that produced `max_output_bytes` is exact for a well-formed
    source, but it is still a prediction about a file the miner produced. If the
    output passes the cap, the process group is killed, the partial y4m is
    removed (so the volume owes nothing for a request that will not finish) and
    the request is refused 413 — the same verdict the projection would have
    given had it seen the truth.
    """
    try:
        canonicalizer.run(
            plan,
            timeout=timeout,
            output_path=output_path,
            max_output_bytes=max_output_bytes,
        )
    except CanonicalizationTooLarge as exc:
        _remove_partial(output_path)
        raise ScoreRejected(
            413,
            {
                "error": "canonicalized_output_too_large",
                "field": field,
                "projected_bytes": exc.limit_bytes,
                "observed_bytes": exc.observed_bytes,
                "detail": (
                    "the canonicalized raw video exceeded the scratch reserved "
                    "for it from the probed stream geometry"
                ),
            },
        ) from exc
    except BaseException:
        # Timeout, cancellation, a tool failure: whatever partial output exists
        # is unusable and must not sit on the volume until the dir is swept.
        _remove_partial(output_path)
        raise


def _remove_partial(path: str) -> None:
    with contextlib.suppress(OSError):
        Path(path).unlink()


def _file_size(path: str) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _dubbing_runtime_health(dubbing: DubbingScoring) -> dict[str, Any]:
    """The dubbing measurement runtime of this worker, for /healthz: its commitment and,
    when the backend can state it, the full preimage. A tool that cannot be identified
    is reported as such; it never fails the health check of the other tracks."""
    try:
        return {
            "digest": dubbing.runtime_commitment(),
            "attestation": dubbing.runtime_attestation(),
        }
    except Exception as exc:  # noqa: BLE001 - health reports, it does not raise
        return {"error": str(exc)[:300]}


# --- metrics -------------------------------------------------------------------------


class WorkerMetrics:
    def __init__(self, registry: CollectorRegistry) -> None:
        self.scorings = Counter(
            "scoring_worker_scorings_total",
            "Scoring requests by track and outcome",
            ["track", "outcome"],
            registry=registry,
        )
        self.gate_failures = Counter(
            "scoring_worker_gate_failures_total",
            "Gate violations by reason code",
            ["reason"],
            registry=registry,
        )
        self.duration = Histogram(
            "scoring_worker_scoring_duration_seconds",
            "Wall-clock duration of one /score request",
            buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
            registry=registry,
        )
        self.vmaf = Histogram(
            "scoring_worker_vmaf_score",
            "Primary-model VMAF of scored items",
            buckets=tuple(float(b) for b in range(0, 101, 10)),
            registry=registry,
        )


# --- health checks -------------------------------------------------------------------


def build_health_checks(
    config: ScoringWorkerConfig, backends: ScoringBackends
) -> dict[str, Callable[[], bool]]:
    """The worker's health checks — shared by /healthz and the HealthServer.

    Both are STATELESS: they read config and the filesystem only, never a
    connection or object owned by another thread. That matters because the
    HealthServer answers /health on its own thread while the event loop and the
    scoring threads are busy — a check that touched their state would report on
    the wrong thread's world (or corrupt it).
    """

    def work_dir_writable() -> bool:
        config.work_dir.mkdir(parents=True, exist_ok=True)
        # Unique per call: two health checks racing on one fixed probe path
        # would make each other spuriously "unhealthy".
        probe_path = config.work_dir / f".healthz-probe-{uuid.uuid4().hex}"
        try:
            probe_path.write_bytes(b"ok")
        finally:
            with contextlib.suppress(OSError):
                probe_path.unlink()
        return True

    def media_tools_present() -> bool:
        if backends.canonicalizer is None:  # fake mode needs no media tools
            return True
        return (
            which(config.ffmpeg_path) is not None
            and which(config.ffprobe_path) is not None
        )

    return {
        "work_dir_writable": work_dir_writable,
        "media_tools_present": media_tools_present,
    }


# --- app factory ---------------------------------------------------------------------


async def _shutdown_scoring_executor(executor: ThreadPoolExecutor | None) -> None:
    """Join owned workers without blocking request deadlines or escaping on cancel."""
    if executor is None:
        return
    joined = asyncio.get_running_loop().run_in_executor(
        None, partial(executor.shutdown, wait=True)
    )
    cancelled = None
    while not joined.done():
        try:
            await asyncio.shield(joined)
        except asyncio.CancelledError as exc:
            cancelled = exc
    joined.result()
    if cancelled is not None:
        raise cancelled


def create_app(
    config: ScoringWorkerConfig,
    backends: ScoringBackends,
    *,
    scoring_config: ScoringConfig | None = None,
    registry: CollectorRegistry | None = None,
) -> FastAPI:
    scoring_cfg = scoring_config if scoring_config is not None else ScoringConfig()
    metrics = WorkerMetrics(registry if registry is not None else CollectorRegistry())
    config.work_dir.mkdir(parents=True, exist_ok=True)
    # A fixed CPU pool bounds thread-local models over the whole app lifetime,
    # including successive request waves. The event loop's default pool cannot.
    executor = (
        ThreadPoolExecutor(
            max_workers=config.max_concurrent, thread_name_prefix="scoring-worker"
        )
        if config.pieapp_device == "cpu"
        else None
    )
    thread_backends = threading.local()
    first_backend_lock = threading.Lock()
    first_backend_available = True

    def _backends_for_thread() -> ScoringBackends:
        nonlocal first_backend_available
        if not (
            config.pieapp_device == "cpu"
            and isinstance(backends.pieapp, PieAppTorchBackend)
            and backends.pieapp.device == "cpu"
        ):
            return backends
        cached = getattr(thread_backends, "backends", None)
        if cached is None:
            with first_backend_lock:
                # Count the startup/preflight model within max_concurrent:
                # the first scoring thread owns it; later threads clone it.
                if first_backend_available:
                    cached = backends
                    first_backend_available = False
                else:
                    cached = replace(backends, pieapp=backends.pieapp.clone())
            thread_backends.backends = cached
        return cached

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            await _shutdown_scoring_executor(executor)

    app = FastAPI(title="vidaio-scoring-worker", lifespan=lifespan)
    app.state.scoring_executor = executor
    semaphore = asyncio.Semaphore(config.max_concurrent)
    # ONE budget for the whole app: the guard has to be collective, or N
    # requests that each fit would still fill the volume between them.
    scratch_budget = ScratchBudget(_byte_limits(config))
    # Round-4 an internal review: whatever the startup sweep could NOT delete is still on
    # the volume, so a budget that starts at zero would overcommit by exactly
    # those bytes. Measured before any request runs (everything under our
    # prefixes at this instant is a leftover) and pre-charged as a reservation
    # admission cannot displace; every scored request retries the deletion and
    # releases what succeeds (see _score_sync).
    residual, unmeasurable = measure_scratch_entries(config.work_dir)
    # Round-5 an internal review: an entry whose subtree could not be fully traversed has
    # an UNBOUNDED true size (a 0700 dir owned by another uid measures as zero
    # while hiding gigabytes) — charging its visible sum would overcommit the
    # volume. It cannot be charged, cannot be swept by us, and therefore the
    # WORKER refuses to start (ScoringWorker reads this and fail_fatal's);
    # bare create_app() users get the ERROR log.
    app.state.unmeasurable_scratch = list(unmeasurable)
    if unmeasurable:
        _LOG.error(
            "leftover scratch cannot be measured (permissions/IO) — its true"
            " size is unbounded and it CANNOT be budgeted; reclaim the work"
            " dir manually",
            extra=log_fields(unmeasurable_entries=unmeasurable),
        )
    if residual:
        charged = scratch_budget.charge_residual(residual)
        if charged:
            _LOG.warning(
                "undeletable scratch from a previous run remains in the work dir"
                " and is PRE-CHARGED against the scratch budget: admission is"
                " reduced by exactly these bytes until a retry sweep reclaims"
                " them",
                extra=log_fields(
                    residual_bytes=charged,
                    residual_entries=len(residual),
                    max_scratch_bytes=scratch_budget.limits.max_scratch_bytes,
                ),
            )
    app.state.scratch_budget = scratch_budget
    health_checks = build_health_checks(config, backends)
    runtime_attestation = (
        dict(backends.runtime_attestation)
        if backends.runtime_attestation is not None
        else payout_runtime_attestation(config, scoring_cfg)
    )
    scorer_version = effective_scorer_version(
        config, scoring_cfg, runtime_attestation=runtime_attestation
    )
    app.state.scorer_version = scorer_version
    app.state.runtime_attestation = runtime_attestation

    async def _acquire_slot(track: str) -> None:
        """Wait for a concurrency slot, but only for a bounded time.

        A saturated worker must SHED load (503 + Retry-After), not queue callers
        indefinitely behind work whose own timeout has not even started yet.
        """
        try:
            await asyncio.wait_for(
                semaphore.acquire(), timeout=config.queue_wait_timeout_seconds
            )
        except TimeoutError:
            metrics.scorings.labels(track=track, outcome="queue_timeout").inc()
            raise HTTPException(
                503,
                detail={
                    "error": "queue_saturated",
                    "detail": (
                        "no scoring slot within "
                        f"{config.queue_wait_timeout_seconds}s "
                        f"(max_concurrent={config.max_concurrent})"
                    ),
                },
                headers={
                    "Retry-After": str(max(1, int(config.queue_wait_timeout_seconds)))
                },
            ) from None

    async def _scored(request: ScoreRequest) -> ItemScore:
        """Run one scoring on a worker thread with a REAL, enforceable deadline.

        Two things make the deadline real. (a) The media work runs as child
        process groups registered on `scope`; cancelling the scope SIGKILLs them,
        so the thread unwinds instead of continuing to burn CPU behind a caller
        that already got its 504. (b) The semaphore slot is released by the
        future's done-callback — i.e. when the work has genuinely finished or
        died — not when this coroutine stops awaiting it. Releasing on the await
        is precisely how a worker ends up running more ffmpeg than
        `max_concurrent` allows.
        """
        loop = asyncio.get_running_loop()
        scope = MediaProcessScope()
        # Dubbing only: the request's budget follows the clip's length, which is known
        # once the item has been read on the scoring thread. It starts at the worker's
        # one budget; every other track keeps exactly that (dubbing_budget is None).
        dubbing_budget = (
            RequestBudget(config.request_timeout) if request.track == TRACK_DUBBING else None
        )

        def _score_on_thread() -> ItemScore:
            with use_request_budget(dubbing_budget):
                return _score_sync(
                    request,
                    config,
                    scoring_cfg,
                    _backends_for_thread(),
                    scorer_version,
                    scope,
                    scratch_budget,
                )

        try:
            future = loop.run_in_executor(
                executor,
                _score_on_thread,
            )
        except BaseException:  # never hold a slot for work that never started
            semaphore.release()
            raise

        def _release(done: "asyncio.Future[ItemScore]") -> None:
            semaphore.release()
            if not done.cancelled():
                done.exception()  # consume: an abandoned failure must not warn

        future.add_done_callback(_release)
        try:
            if dubbing_budget is not None:
                return await dubbing_budget.wait(future)
            return await asyncio.wait_for(
                asyncio.shield(future), timeout=config.request_timeout
            )
        except (TimeoutError, asyncio.CancelledError):
            # Kill the work itself. Non-blocking: `scope.cancel()` signals the
            # process groups and returns; the slot frees when the thread does.
            scope.cancel()
            raise

    @app.post("/score", response_model=ScoreResponse)
    async def score(request: ScoreRequest) -> ScoreResponse:
        track = request.track if request.track in _TRACKS else "unknown"
        started = time.perf_counter()
        try:
            # Admission BEFORE any work: this worker answers only for itself.
            check_scorer_version(request.scorer_version, scorer_version)
            await _acquire_slot(track)
            item = await _scored(request)
        except ScoreRejected as exc:
            # 503 = shed (a budget/queue that frees itself), 500 = our fault,
            # everything else = the request was refused on its merits.
            outcome = {503: "shed", 500: "internal_error"}.get(
                exc.status_code, "rejected"
            )
            metrics.scorings.labels(track=track, outcome=outcome).inc()
            raise HTTPException(
                exc.status_code, detail=exc.payload, headers=exc.headers
            ) from exc
        except NotConfiguredError as exc:
            metrics.scorings.labels(track=track, outcome="not_configured").inc()
            raise HTTPException(
                501, detail={"error": "backend_not_configured", "detail": str(exc)}
            ) from exc
        except (TimeoutError, MediaToolTimeout, MediaWorkCancelled) as exc:
            metrics.scorings.labels(track=track, outcome="timeout").inc()
            _LOG.warning(
                "scoring timed out; the caller gets 504",
                extra={"fields": {"track": track, "item_id": request.item_id, "detail": str(exc)[:600]}},
            )
            raise HTTPException(
                504, detail={"error": "scoring_timeout", "detail": str(exc)}
            ) from exc
        except MediaToolError as exc:
            metrics.scorings.labels(track=track, outcome="tool_error").inc()
            # The only record of WHY a media tool failed: the caller sees a 502 body,
            # but nothing else persists the cause (the authority logs only the status).
            _LOG.warning(
                "media tool failed; the caller gets 502",
                extra={"fields": {"track": track, "item_id": request.item_id, "detail": str(exc)[:600]}},
            )
            raise HTTPException(
                502, detail={"error": "media_tool_failed", "detail": str(exc)}
            ) from exc
        finally:
            metrics.duration.observe(time.perf_counter() - started)

        outcome = "scored" if item.gate_passed else "gate_failed"
        metrics.scorings.labels(track=track, outcome=outcome).inc()
        for violation in item.violations:
            metrics.gate_failures.labels(reason=violation.code.value).inc()
        vmaf_value = item.metrics.get("vmaf")
        if isinstance(vmaf_value, (int, float)):
            metrics.vmaf.observe(float(vmaf_value))

        packet = item.to_json()
        return ScoreResponse(
            item_score_json=packet,
            packet_digest=hashlib.sha256(packet.encode("utf-8")).hexdigest(),
        )

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        checks: dict[str, bool] = {}
        ok = True
        for name, check in health_checks.items():
            try:
                healthy = bool(check())
            except Exception:  # noqa: BLE001 - a failing check is an unhealthy check
                healthy = False
            checks[name] = healthy
            ok = ok and healthy
        body: dict[str, Any] = {
            "service": ScoringWorker.name,
            "status": "ok" if ok else "degraded",
            "checks": checks,
            # Published so a caller can align its ScoreRequest.scorer_version
            # (or its audit bundle) with the scorer that will actually run,
            # instead of discovering the mismatch as a 409 per request.
            "scorer_version": scorer_version,
            # Full preimage for the runtime stamp in every measured packet.
            # It contains only public release/tool identity, never secrets.
            "runtime_commitment": {
                "digest": runtime_commitment_digest(runtime_attestation),
                "attestation": runtime_attestation,
            },
        }
        if backends.dubbing is not None:
            # Only on a worker that scores dubbing: the measurement runtime a dubbing
            # manifest has to anchor (``dubbing.measure_runtime``) for this worker to
            # score it. Absent everywhere else, so no other body changes.
            body["dubbing_runtime"] = _dubbing_runtime_health(backends.dubbing)
        return JSONResponse(body, status_code=200 if ok else 503)

    return app


# --- service -------------------------------------------------------------------------


class _EmbeddedServer(uvicorn.Server):
    """Uvicorn server that leaves signal handling to BaseService."""

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        yield


class ApiServerFailed(RuntimeError):
    """The worker's HTTP server stopped serving (bind failure, protocol crash)."""


class ScoringWorker(BaseService):
    """The long-running scoring worker process (BaseService lifecycle).

    Config sections: ``scoring_worker`` (this service) + ``scoring`` (the shared
    scoring levers). ``backends`` may be injected for tests; otherwise the
    ``backend: real`` composition shells out to ffmpeg/ffprobe. ``backend: fake``
    without injected backends is refused — the worker never invents a fake on its
    own (a fake must be an explicit test-time composition).
    """

    name = "scoring-worker"

    def __init__(
        self,
        raw_config: dict[str, Any],
        *,
        backends: ScoringBackends | None = None,
    ) -> None:
        config = section(raw_config, "scoring_worker", ScoringWorkerConfig)
        super().__init__(raw_config, metrics_port=config.metrics_port)
        self.config = config
        self.scoring_config = section(raw_config, "scoring", ScoringConfig)
        #: Flipped when the HTTP server task ends without a stop request — a live
        #: process with no API must report unhealthy so a supervisor replaces it.
        self._api_failed = False
        config.work_dir.mkdir(parents=True, exist_ok=True)
        swept = sweep_work_dir(config.work_dir)
        if swept:
            self.log.info(
                "swept stale scoring scratch dirs", extra=log_fields(removed=swept)
            )
        if backends is None:
            if config.backend != "real":
                raise ValueError(
                    "backend 'fake' requires explicitly injected backends — the "
                    "worker never composes fake metric backends on its own"
                )
            backends = real_backends(config, scoring_config=self.scoring_config)
        self.backends = backends
        supplied_backend_attestation = backends.runtime_attestation
        backend_attestation = (
            dict(backends.runtime_attestation)
            if supplied_backend_attestation is not None
            else payout_runtime_attestation(config, self.scoring_config)
        )
        # An earning scorer is not allowed to mint packets from a developer
        # checkout, a native process, or an otherwise unqualified runtime.  The
        # report-mode seam remains available for unit tests and local tooling;
        # the real-chain composition is fail-closed at the constructor itself so
        # an entrypoint cannot accidentally bypass a separate preflight.
        from vidaio.chain.factory import ChainConfig

        if section(raw_config, "chain", ChainConfig).mode == "bittensor":
            # Never let an injected backend merely *claim* a release identity.
            # Re-probe this process and require an exact commitment match.
            runtime_attestation = payout_runtime_attestation(
                config, self.scoring_config
            )
            require_canonical_release_runtime(runtime_attestation)
            if supplied_backend_attestation is None:
                raise RuntimeError(
                    "Bittensor scoring backends must carry the canonical runtime "
                    "attestation produced by real_backends"
                )
            if getattr(backends.pieapp, "device", None) != "cpu":
                raise RuntimeError(
                    "Bittensor payout PieAPP backend must execute on CPU"
                )
            require_attested_backend_versions(runtime_attestation, backends.versions)
            if runtime_commitment_digest(backend_attestation) != runtime_commitment_digest(
                runtime_attestation
            ):
                raise RuntimeError(
                    "scoring backend runtime attestation differs from the "
                    "independently probed canonical payout runtime"
                )
        else:
            runtime_attestation = backend_attestation
        self.scorer_version = effective_scorer_version(
            config,
            self.scoring_config,
            runtime_attestation=runtime_attestation,
        )
        self.app = create_app(
            config,
            backends,
            scoring_config=self.scoring_config,
            registry=self.health.registry,
        )
        # Round-4 an internal review: leftovers bigger than the WHOLE budget mean not one
        # request can ever be admitted honestly — that is an operator problem
        # (reclaim the work dir), not something to paper over by overcommitting
        # the volume. Fail fatally so a supervisor restarts us into a fixed
        # world instead of us serving 503s forever.
        residual_bytes = self.app.state.scratch_budget.residual_bytes
        if residual_bytes > config.max_scratch_bytes:
            self.fail_fatal(
                "undeletable scratch left over from a previous run exceeds the"
                f" entire scratch budget ({residual_bytes} residual bytes >"
                f" max_scratch_bytes={config.max_scratch_bytes});"
                f" an operator must reclaim {config.work_dir} by hand"
            )
        # Round-5 an internal review: an UNMEASURABLE leftover is worse than a big one —
        # its true size is unbounded, so no budget can honestly admit anything
        # next to it. Refuse to serve until an operator reclaims it.
        unmeasurable = list(getattr(self.app.state, "unmeasurable_scratch", ()))
        if unmeasurable:
            self.fail_fatal(
                "leftover scratch cannot be measured (permissions/IO) and its"
                " true size is unbounded — no admission next to it is honest;"
                f" an operator must reclaim by hand: {', '.join(unmeasurable)}"
            )
        for check_name, check in build_health_checks(config, backends).items():
            self.health.register_check(check_name, check)
        self.health.register_check("http_api_serving", lambda: not self._api_failed)

    def close(self) -> None:
        """Join all owned CPU scoring threads, including abandoned requests."""
        executor = self.app.state.scoring_executor
        if executor is not None:
            executor.shutdown(wait=True)

    async def _serve_api(self, server: uvicorn.Server) -> None:
        """Run uvicorn, converting its startup ``sys.exit`` into a normal error.

        uvicorn signals a bind failure with ``sys.exit(3)``. Raised inside a
        task, that SystemExit travels asyncio's BaseException path and tears the
        event loop down on the spot — before we could mark ourselves unhealthy
        or shut anything down cleanly. Turning it into an ordinary exception
        keeps the failure ours to handle (and still ends the process non-zero,
        because :meth:`run` re-raises it).
        """
        try:
            await server.serve()
        except SystemExit as exc:
            raise ApiServerFailed(
                f"http server exited during startup (code {exc.code})"
            ) from exc

    async def run(self) -> None:
        server = _EmbeddedServer(
            uvicorn.Config(
                self.app,
                host=self.config.host,
                port=self.config.port,
                log_level="warning",
                access_log=False,
            )
        )
        serve_task = asyncio.create_task(
            self._serve_api(server), name="scoring-worker-http"
        )
        stop_task = asyncio.create_task(
            self.stopping.wait(), name="scoring-worker-stop"
        )
        try:
            await asyncio.wait(
                {serve_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if serve_task.done() and not self.stopping.is_set():
                # The API died on its own (bind failure, protocol crash). Staying
                # alive-and-"healthy" with no /score is the worst outcome: the
                # supervisor would never replace us and callers would just time
                # out. Fail closed AND fatally — a plain stop exits 0, which the
                # supervisor reads as "deliberate shutdown, do not restart"
                #.
                self._api_failed = True
                self.fail_fatal(
                    "http api exited unexpectedly; the worker has no /score"
                    f" (port={self.config.port} error={_task_error(serve_task)})"
                )
        finally:
            try:
                server.should_exit = True
                stop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stop_task
                try:
                    await serve_task
                except asyncio.CancelledError:
                    raise
                except BaseException:
                    # Re-raised deliberately: this worker's API failure has its own
                    # typed error (ApiServerFailed) and callers assert on it. It also
                    # satisfies the exit-code contract on its own — an exception out
                    # of run() is a NON-ZERO exit, which is all the supervisor needs
                    # to restart us. `fail_fatal` above has already flipped health and
                    # logged the reason CRITICAL; this just keeps the typed cause.
                    self._api_failed = True
                    raise
            finally:
                await _shutdown_scoring_executor(self.app.state.scoring_executor)


def _task_error(task: "asyncio.Task[Any]") -> str:
    """Readable reason a finished task ended (SystemExit included)."""
    if task.cancelled():
        return "cancelled"
    exc = task.exception()
    return f"{type(exc).__name__}: {exc}" if exc is not None else "clean exit"
