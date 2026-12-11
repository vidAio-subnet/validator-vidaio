"""Scoring configuration — every lever of the score composition, gates and aggregation.

Defaults mirror the authoritative spec (the design spec §02/§18):

* upscaling final  = 0.1 * exp(6.979 * (0.5*s_q + 0.5*s_l - 0.5)), s_l log base 321
* compression final = min(1, (0.7*comp + 0.3*vmaf/100) / 1.12), rate >= 0.80 -> 0
* VMAF gate for upscaling at vmaf/100 < 0.5; VMAF model-delta gate <= 3.0
* file-size caps: 8x for 2x upscale, 20x for 4x upscale
* worst-decile aggregation fraction 0.1

Load via ``vidaio.core.config.section(raw, "scoring", ScoringConfig)``; every field is
overridable from ``config/default.yaml`` or ``VIDAIO__SCORING__<KEY>`` env vars.
"""

from __future__ import annotations

import math

from typing import Literal

from pydantic import BaseModel, Field, model_validator

TRACK_COMPRESSION = "compression"
TRACK_UPSCALING = "upscaling"
TRACK_REMOVAL = "removal"
TRACK_INTERPOLATION = "interpolation"
TRACK_DUBBING = "dubbing"

#: Tolerance for weight-sum checks — weights that must partition 1.0 may carry float
#: representation error (0.3 + 0.3 + 0.4 == 0.9999999999999999), nothing more.
_WEIGHT_SUM_TOLERANCE = 1e-9


def _require_finite_config(name: str, value: float) -> None:
    """Fail CLOSED at construction: a NaN/inf config lever must never reach a formula
    (NaN compares False against every threshold and would silently disable it)."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _require_unit_interval(name: str, value: float) -> None:
    _require_finite_config(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


class CompressionWeights(BaseModel):
    """Weights of the two scored terms of the compression formula (spec: 0.7 / 0.3).

    Each weight must be finite and in [0, 1]. The pair deliberately need NOT sum to 1:
    the spec's ``min(1, .)`` safety clamp exists precisely for non-default weights.
    """

    comp: float = 0.7
    vmaf: float = 0.3

    @model_validator(mode="after")
    def _finite(self) -> "CompressionWeights":
        _require_unit_interval("compression_weights.comp", self.comp)
        _require_unit_interval("compression_weights.vmaf", self.vmaf)
        return self


class AggregateWeights(BaseModel):
    """Competition aggregate final_score weights (spec §02, manifest-injectable).

    Each weight is finite in [0, 1] and the three must partition 1.0 (within float
    representation tolerance) — the aggregate is a convex combination, so a manifest
    that leaks or mints weight mass is a config error, not a scoring outcome.
    """

    quality: float = 0.6
    cost_efficiency: float = 0.25
    length_coverage: float = 0.15

    @model_validator(mode="after")
    def _finite_and_convex(self) -> "AggregateWeights":
        _require_unit_interval("aggregate_weights.quality", self.quality)
        _require_unit_interval("aggregate_weights.cost_efficiency", self.cost_efficiency)
        _require_unit_interval("aggregate_weights.length_coverage", self.length_coverage)
        total = self.quality + self.cost_efficiency + self.length_coverage
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"aggregate_weights must sum to 1.0, got {total!r}")
        return self


class RemovalWeights(BaseModel):
    """Weights of the two scored terms of the object-removal formula (0.6 / 0.4)."""

    psnr: float = 0.6
    lpips: float = 0.4

    @model_validator(mode="after")
    def _finite(self) -> "RemovalWeights":
        _require_unit_interval("removal_weights.psnr", self.psnr)
        _require_unit_interval("removal_weights.lpips", self.lpips)
        total = self.psnr + self.lpips
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"removal_weights must sum to 1.0, got {total!r}")
        return self


class InterpolationWeights(BaseModel):
    """Weights of the three scored terms of the frame-interpolation formula (0.3 / 0.3 / 0.4)."""

    psnr: float = 0.3
    ssim: float = 0.3
    lpips: float = 0.4

    @model_validator(mode="after")
    def _finite(self) -> "InterpolationWeights":
        _require_unit_interval("interpolation_weights.psnr", self.psnr)
        _require_unit_interval("interpolation_weights.ssim", self.ssim)
        _require_unit_interval("interpolation_weights.lpips", self.lpips)
        total = self.psnr + self.ssim + self.lpips
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"interpolation_weights must sum to 1.0, got {total!r}")
        return self



class UpscalingFaithfulWeights(BaseModel):
    """Weights of the three scored terms of the faithful upscaling formula (0.3 / 0.3 / 0.4)."""

    psnr: float = 0.3
    ssim: float = 0.3
    lpips: float = 0.4

    @model_validator(mode="after")
    def _finite(self) -> "UpscalingFaithfulWeights":
        _require_unit_interval("upscaling_faithful_weights.psnr", self.psnr)
        _require_unit_interval("upscaling_faithful_weights.ssim", self.ssim)
        _require_unit_interval("upscaling_faithful_weights.lpips", self.lpips)
        total = self.psnr + self.ssim + self.lpips
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"upscaling_faithful_weights must sum to 1.0, got {total!r}")
        return self


class UpscalingGenerativeWeights(BaseModel):
    """Weights of the three terms of the generative upscaling score (0.55 / 0.15 / 0.30):
    full-reference fidelity, temporal consistency and capped no-reference quality.

    The temporal term is capped at the original's own stability, so a blurred upscale earns
    it in full: at 0.30 it let plain Lanczos outscore the generative baseline (2026-11-16
    calibration, DECISIONS #44). At 0.15 it stays an anti-flicker guard."""

    fr: float = 0.55
    temporal: float = 0.15
    nr: float = 0.30

    @model_validator(mode="after")
    def _finite(self) -> "UpscalingGenerativeWeights":
        _require_unit_interval("upscaling_generative_weights.fr", self.fr)
        _require_unit_interval("upscaling_generative_weights.temporal", self.temporal)
        _require_unit_interval("upscaling_generative_weights.nr", self.nr)
        total = self.fr + self.temporal + self.nr
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"upscaling_generative_weights must sum to 1.0, got {total!r}")
        return self


class GenerativeAnchor(BaseModel):
    """Normalisation band of one generative metric, on a higher-is-better scale.

    ``floor`` maps to 0 and ``anchor`` to 1: the medians of the weakest and the strongest
    public baseline upscaler on that metric (see :class:`UpscalingGenerativeAnchors`)."""

    floor: float
    anchor: float

    @model_validator(mode="after")
    def _ordered(self) -> "GenerativeAnchor":
        _require_finite_config("generative anchor floor", self.floor)
        _require_finite_config("generative anchor anchor", self.anchor)
        if not self.anchor > self.floor:
            raise ValueError(f"generative anchor must exceed its floor, got {self.floor!r} -> {self.anchor!r}")
        return self


class UpscalingGenerativeAnchors(BaseModel):
    """The normalisation bands of one upscale factor.

    Calibrated on 2026-11-16 (the project design record #44): 18 public clips (practice pack 004 and
    degraded Blender open-movie excerpts, never used for a hidden set) upscaled by Lanczos,
    Real-ESRGAN and SeedVR2-3B on an A100 and scored by this scorer. Per factor and metric the
    band runs from the weakest to the strongest baseline's median: the generative reference
    did not beat Real-ESRGAN on every metric, so "floor = non-generative, anchor = generative"
    could not hold for all four. The scoring config digest commits these values.

    * ``dists_similarity`` — ``1 - DISTS`` against the sealed original;
    * ``lpips_similarity`` — ``1 - LPIPS-VGG`` against the sealed original;
    * ``temporal``         — reference warp error / candidate warp error, capped at 1;
    * ``nr_ratio``         — candidate no-reference quality / the reference's own, capped
      at ``1 + upscaling_generative_nr_cap``.
    """

    dists_similarity: GenerativeAnchor
    lpips_similarity: GenerativeAnchor
    temporal: GenerativeAnchor
    nr_ratio: GenerativeAnchor


def _calibrated_generative_anchors() -> dict[int, UpscalingGenerativeAnchors]:
    """Baseline medians of the 2026-11-16 calibration (weakest -> strongest per metric)."""
    return {
        2: UpscalingGenerativeAnchors(
            dists_similarity=GenerativeAnchor(floor=0.886, anchor=0.901),  # Lanczos -> SeedVR2-3B
            lpips_similarity=GenerativeAnchor(floor=0.696, anchor=0.759),  # SeedVR2-3B -> Lanczos
            temporal=GenerativeAnchor(floor=0.693, anchor=1.0),  # SeedVR2-3B -> Lanczos
            nr_ratio=GenerativeAnchor(floor=0.503, anchor=1.049),  # Lanczos -> Real-ESRGAN
        ),
        4: UpscalingGenerativeAnchors(
            dists_similarity=GenerativeAnchor(floor=0.826, anchor=0.896),  # Lanczos -> SeedVR2-3B
            lpips_similarity=GenerativeAnchor(floor=0.616, anchor=0.677),  # Lanczos -> SeedVR2-3B
            temporal=GenerativeAnchor(floor=0.778, anchor=0.973),  # SeedVR2-3B -> Lanczos
            nr_ratio=GenerativeAnchor(floor=0.143, anchor=0.664),  # Lanczos -> SeedVR2-3B
        ),
    }


class ScoringConfig(BaseModel):
    # --- gates -------------------------------------------------------------
    #: Upscaling VMAF pass/fail gate on the vmaf/100 scale (< 0.5 -> score 0).
    vmaf_gate_upscaling: float = 0.5
    #: Compression rate at/above which the item scores 0 (needs >= 1.25x shrink).
    compression_rate_max: float = 0.80
    #: Max allowed |delta| between the two VMAF model runs (anti model-gaming gate).
    vmaf_model_delta_max: float = 3.0
    #: Fail-closed default: the model-delta gate REQUIRES a secondary VMAF run and
    #: treats its absence as a METRIC_MISSING violation. A track whose pipeline
    #: genuinely has no secondary model run must say so by setting this to False,
    #: which records an informational GateSkip on the context — never a silent pass.
    require_secondary_vmaf: bool = True
    #: Candidate byte-size caps relative to the miner *input* payload, per upscale factor.
    file_size_caps: dict[int, float] = Field(default_factory=lambda: {2: 8.0, 4: 20.0})
    #: Codecs a candidate stream may use (EncodingGate).
    codec_allowlist: tuple[str, ...] = ("h264", "hevc", "vp9", "av1")
    #: Per-track VMAF thresholds on the 0-100 scale. The competition manifest overrides
    #: the compression threshold per item; this is the standing default. The upscaling
    #: floor is derived from ``vmaf_gate_upscaling`` (see :meth:`vmaf_floor`).
    vmaf_thresholds: dict[str, float] = Field(
        default_factory=lambda: {TRACK_COMPRESSION: 90.0}
    )
    #: Which reference the compression QUALITY term and the VMAF floor are measured
    #: against. "miner_input": the served input (what the miner received and can
    #: measure itself; equals the anti-gaming primary run, so miner-side and
    #: validator-side VMAF agree exactly). "pristine": the sealed holdout (the launch
    #: behaviour; the miner cannot measure it and must keep a blind margin above the
    #: floor). The pristine-basis number is always published as metrics.vmaf_pristine.
    compression_vmaf_basis: Literal["pristine", "miner_input"] = "miner_input"
    # --- object-removal track (vidaio/scoring/removal.py) ---------------------------
    removal_weights: RemovalWeights = Field(default_factory=RemovalWeights)
    #: a miner must beat the validator's free temporal-median fill by this many dB
    #: of in-mask PSNR (and have a lower LPIPS) or the item is zeroed
    removal_psnr_margin_db: float = 1.5
    #: dB of PSNR above the free-fill floor that maps to s_psnr = 1
    removal_psnr_span_db: float = 8.0
    #: in-mask warp error may not exceed this multiple of the reference's own warp
    #: error (temporal consistency is a cap, never a reward)
    removal_warp_cap_factor: float = 5.0
    #: floor for the reference warp error used by the cap (8-bit mean abs units), so a
    #: perfectly static reference does not make the cap zero
    removal_warp_floor: float = 0.5
    #: outside the mask the output must equal the served input: max per-frame mean abs
    #: RGB difference (8-bit units) tolerated, else OUTSIDE_REGION_MODIFIED
    removal_outside_tolerance: float = 3.0
    #: LPIPS is evaluated on every k-th masked frame (cost control; SSIM/PSNR on all)
    removal_lpips_stride: int = 4
    #: LPIPS-VGG is evaluated on the mask's bounding box (padded 32 px); a box whose long
    #: side exceeds this is downscaled (INTER_AREA, both sides identically) before the net.
    #: Bounds the per-candidate cost at 1080p+ and keeps the input at the scale LPIPS was
    #: calibrated on; 0 disables the bound.
    removal_lpips_max_side: int = 256
    # --- frame-interpolation track (vidaio/scoring/interpolation.py) ------------------
    interpolation_weights: InterpolationWeights = Field(default_factory=InterpolationWeights)
    #: dB of PSNR above the hold/blend floor that maps to s_psnr = 1
    interpolation_psnr_span_db: float = 8.0
    #: the input frames must come back unchanged at the even output positions: max
    #: per-frame mean abs RGB difference (8-bit units) tolerated, else KEPT_FRAMES_MODIFIED
    interpolation_kept_tolerance: float = 3.0
    #: LPIPS is evaluated on every k-th inserted frame (cost control; PSNR/SSIM on all)
    interpolation_lpips_stride: int = 4
    #: frames are downscaled (INTER_AREA, all sides identically) so the long side is at
    #: most this before LPIPS-VGG; bounds the per-candidate cost at 1080p+; 0 disables
    interpolation_lpips_max_side: int = 512
    # --- faithful upscaling (competitions; vidaio/scoring/upscaling_faithful.py) -------
    #: Used when a request asks for ``params["scoring"] = "faithful"`` on the upscaling track;
    #: the PieAPP/VMAF upscaling formula above stays for every other upscaling request.
    upscaling_faithful_weights: UpscalingFaithfulWeights = Field(default_factory=UpscalingFaithfulWeights)
    #: dB of PSNR above the Lanczos floor that maps to s_psnr = 1
    upscaling_faithful_psnr_span_db: float = 6.0
    #: LPIPS is evaluated on every k-th frame (cost control; PSNR/SSIM on all frames)
    upscaling_faithful_lpips_stride: int = 4
    #: frames are downscaled (INTER_AREA) so the long side is at most this before LPIPS-VGG
    upscaling_faithful_lpips_max_side: int = 512
    # --- generative upscaling (competitions; vidaio/scoring/upscaling_generative.py) -----
    #: Used when an upscaling request asks for ``params["scoring"] = "generative"``.
    upscaling_generative_weights: UpscalingGenerativeWeights = Field(
        default_factory=UpscalingGenerativeWeights
    )
    #: Per-factor normalisation bands, calibrated on public baseline runs (2026-11-16).
    upscaling_generative_anchors: dict[int, UpscalingGenerativeAnchors] = Field(
        default_factory=_calibrated_generative_anchors
    )
    #: Full frames sampled per clip for DISTS, LPIPS and the no-reference metric (evenly
    #: spaced, phase derived from the held-out reference digest).
    upscaling_generative_fr_frames: int = 3
    #: Long-side bound of the sampled frames before DISTS/LPIPS/NR; 0 = native full frames
    #: (generated detail is judged at the delivered resolution).
    upscaling_generative_fr_max_side: int = 0
    #: Temporal term: frames are area-downscaled to this long side before the reference's
    #: DIS optical flow and the warp errors are computed (0 = native).
    upscaling_generative_temporal_max_side: int = 960
    #: Floor of the reference warp error in the temporal ratio (8-bit mean abs units), so a
    #: static reference does not make the ratio degenerate.
    upscaling_generative_warp_floor: float = 0.5
    #: The no-reference quality counts up to the reference clip's own value times 1 + cap.
    upscaling_generative_nr_cap: float = 0.05
    #: Low-resolution consistency gate: the output Lanczos-downscaled to the served input's
    #: geometry and both blurred must reach max(min, floor) dB of luma PSNR against the input.
    upscaling_generative_lowres_psnr_min_db: float = 28.0
    #: Calibrated part of that threshold (e.g. baseline - 2 dB); 0 = only the minimum applies.
    upscaling_generative_lowres_psnr_floor_db: float = 0.0
    #: Gaussian sigma (pixels at the input geometry) applied to both sides of that gate.
    upscaling_generative_lowres_blur_sigma: float = 1.0
    #: Colour gate: mean CIEDE2000 against the sealed original, on frames area-downscaled to
    #: ``upscaling_generative_color_max_side`` (regional colour, not texture), at most this.
    #: 6.0: honest baselines reached 4.07 at most in the 2026-11-16 calibration (x4, heavy
    #: degradations); a visible colour cast is well above it.
    upscaling_generative_color_delta_e_max: float = 6.0
    upscaling_generative_color_max_side: int = 256
    #: Score the candidate after a light delivery encode (x264, this CRF, one thread).
    upscaling_generative_delivery_encode: bool = False
    upscaling_generative_delivery_crf: int = 18
    # --- streaming compression (competitions; vidaio/scoring/streaming.py) ----------------
    #: Used when a compression request asks for ``params["scoring"] = "streaming"``: VMAF at
    #: or below this scores 0, 100 scores 1 (linear between).
    streaming_vmaf_floor: float = 60.0
    #: the average bitrate may exceed the clip's budget by this fraction (rounding slack)
    streaming_rate_tolerance: float = 0.01
    #: Width (in VMAF points) of the sub-threshold band the compression spec calls out
    #: (``vmaf < threshold - 5 -> 0``). See vidaio/scoring/compression.py for the
    #: documented reading of scores inside the band.
    compression_vmaf_band: float = 5.0

    # --- compression formula ----------------------------------------------
    compression_weights: CompressionWeights = Field(default_factory=CompressionWeights)
    #: Normalization constant of the compression formula (spec: divide by 1.12).
    compression_norm: float = 1.12

    # --- upscaling formula -------------------------------------------------
    #: Length score log base: s_l = log(1 + content_length) / log(321), clamped to 1.
    upscale_length_log_base: float = 321.0
    #: Exponent of the upscaling final: 0.1 * exp(6.979 * (s_pre - 0.5)).
    upscale_exponent: float = 6.979
    upscale_coefficient: float = 0.1
    #: PieAPP samples this many consecutive frames from the derived start frame.
    pieapp_sample_window: int = 4

    # --- aggregation ------------------------------------------------------
    #: Fraction of worst items averaged by worst-decile aggregation (spec §18).
    worst_decile_fraction: float = 0.1
    aggregate_weights: AggregateWeights = Field(default_factory=AggregateWeights)

    @model_validator(mode="after")
    def _sane(self) -> "ScoringConfig":
        # Finiteness FIRST, on every float lever (fail closed): NaN compares False
        # against any bound, so e.g. a NaN compression_norm previously sailed past
        # the `<= 0` check and composed to score 1.0. Nested weight models validate
        # themselves at construction.
        scalars = {
            "vmaf_gate_upscaling": self.vmaf_gate_upscaling,
            "compression_rate_max": self.compression_rate_max,
            "vmaf_model_delta_max": self.vmaf_model_delta_max,
            "compression_vmaf_band": self.compression_vmaf_band,
            "compression_norm": self.compression_norm,
            "upscale_length_log_base": self.upscale_length_log_base,
            "upscale_exponent": self.upscale_exponent,
            "upscale_coefficient": self.upscale_coefficient,
            "worst_decile_fraction": self.worst_decile_fraction,
            "removal_psnr_margin_db": self.removal_psnr_margin_db,
            "removal_psnr_span_db": self.removal_psnr_span_db,
            "removal_warp_cap_factor": self.removal_warp_cap_factor,
            "removal_warp_floor": self.removal_warp_floor,
            "removal_outside_tolerance": self.removal_outside_tolerance,
            "interpolation_psnr_span_db": self.interpolation_psnr_span_db,
            "interpolation_kept_tolerance": self.interpolation_kept_tolerance,
            "upscaling_faithful_psnr_span_db": self.upscaling_faithful_psnr_span_db,
            "streaming_vmaf_floor": self.streaming_vmaf_floor,
            "streaming_rate_tolerance": self.streaming_rate_tolerance,
        }
        for name, value in scalars.items():
            _require_finite_config(name, value)
        # object removal: a zero span would divide by zero in every score, and a
        # negative margin/cap/floor/tolerance would invert the zero rules
        for name, value, strictly in (
            ("removal_psnr_span_db", self.removal_psnr_span_db, True),
            ("removal_warp_cap_factor", self.removal_warp_cap_factor, True),
            ("removal_psnr_margin_db", self.removal_psnr_margin_db, False),
            ("removal_warp_floor", self.removal_warp_floor, False),
            ("removal_outside_tolerance", self.removal_outside_tolerance, False),
        ):
            if value < 0.0 or (strictly and value == 0.0):
                bound = "> 0" if strictly else ">= 0"
                raise ValueError(f"{name} must be {bound}, got {value!r}")
        # frame interpolation: a zero span divides by zero; a negative tolerance would
        # reject every output
        if self.interpolation_psnr_span_db <= 0.0:
            raise ValueError(
                f"interpolation_psnr_span_db must be > 0, got {self.interpolation_psnr_span_db!r}"
            )
        if self.interpolation_kept_tolerance < 0.0:
            raise ValueError(
                f"interpolation_kept_tolerance must be >= 0, got {self.interpolation_kept_tolerance!r}"
            )
        if self.interpolation_lpips_stride < 1:
            raise ValueError(
                f"interpolation_lpips_stride must be >= 1, got {self.interpolation_lpips_stride!r}"
            )
        if self.interpolation_lpips_max_side < 0:
            raise ValueError(
                f"interpolation_lpips_max_side must be >= 0, got {self.interpolation_lpips_max_side!r}"
            )
        if self.upscaling_faithful_psnr_span_db <= 0.0:
            raise ValueError(
                f"upscaling_faithful_psnr_span_db must be > 0, got {self.upscaling_faithful_psnr_span_db!r}"
            )
        if self.upscaling_faithful_lpips_stride < 1:
            raise ValueError(
                f"upscaling_faithful_lpips_stride must be >= 1, got {self.upscaling_faithful_lpips_stride!r}"
            )
        if self.upscaling_faithful_lpips_max_side < 0:
            raise ValueError(
                f"upscaling_faithful_lpips_max_side must be >= 0, got {self.upscaling_faithful_lpips_max_side!r}"
            )
        self._check_generative()
        if not 0.0 <= self.streaming_vmaf_floor < 100.0:
            raise ValueError(f"streaming_vmaf_floor must be in [0, 100), got {self.streaming_vmaf_floor!r}")
        if not 0.0 <= self.streaming_rate_tolerance <= 0.25:
            raise ValueError(
                f"streaming_rate_tolerance must be in [0, 0.25], got {self.streaming_rate_tolerance!r}"
            )
        if self.removal_lpips_stride < 1:
            raise ValueError(f"removal_lpips_stride must be >= 1, got {self.removal_lpips_stride!r}")
        if self.removal_lpips_max_side < 0:
            raise ValueError(
                f"removal_lpips_max_side must be >= 0, got {self.removal_lpips_max_side!r}"
            )
        for factor, cap in self.file_size_caps.items():
            _require_finite_config(f"file_size_caps[{factor}]", cap)
            if cap <= 0.0:
                raise ValueError(f"file_size_caps[{factor}] must be > 0, got {cap!r}")
        for track, threshold in self.vmaf_thresholds.items():
            _require_finite_config(f"vmaf_thresholds[{track!r}]", threshold)
            if not 0.0 <= threshold <= 100.0:
                raise ValueError(
                    f"vmaf_thresholds[{track!r}] must be in [0, 100], got {threshold!r}"
                )
        # Range sanity on the finite values.
        if not 0.0 < self.vmaf_gate_upscaling <= 1.0:
            raise ValueError("vmaf_gate_upscaling must be in (0, 1]")
        if not 0.0 < self.compression_rate_max <= 1.0:
            raise ValueError("compression_rate_max must be in (0, 1]")
        if self.vmaf_model_delta_max < 0.0:
            raise ValueError("vmaf_model_delta_max must be >= 0")
        if self.compression_vmaf_band < 0.0:
            raise ValueError("compression_vmaf_band must be >= 0")
        if not 0.0 < self.worst_decile_fraction <= 1.0:
            raise ValueError("worst_decile_fraction must be in (0, 1]")
        if self.upscale_length_log_base <= 1.0:
            raise ValueError("upscale_length_log_base must be > 1")
        if self.upscale_exponent <= 0.0:
            raise ValueError("upscale_exponent must be > 0")
        if self.upscale_coefficient <= 0.0:
            raise ValueError("upscale_coefficient must be > 0")
        if self.compression_norm <= 0.0:
            raise ValueError("compression_norm must be > 0")
        if self.pieapp_sample_window < 1:
            raise ValueError("pieapp_sample_window must be >= 1")
        return self

    def _check_generative(self) -> None:
        for name in (
            "upscaling_generative_warp_floor",
            "upscaling_generative_nr_cap",
            "upscaling_generative_lowres_psnr_min_db",
            "upscaling_generative_lowres_psnr_floor_db",
            "upscaling_generative_lowres_blur_sigma",
            "upscaling_generative_color_delta_e_max",
        ):
            value = getattr(self, name)
            _require_finite_config(name, value)
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value!r}")
        if self.upscaling_generative_lowres_blur_sigma <= 0.0:
            raise ValueError("upscaling_generative_lowres_blur_sigma must be > 0")
        if self.upscaling_generative_warp_floor <= 0.0:
            raise ValueError("upscaling_generative_warp_floor must be > 0")
        if self.upscaling_generative_nr_cap > 1.0:
            raise ValueError("upscaling_generative_nr_cap must be in [0, 1]")
        if self.upscaling_generative_fr_frames < 1:
            raise ValueError("upscaling_generative_fr_frames must be >= 1")
        for name in (
            "upscaling_generative_fr_max_side",
            "upscaling_generative_temporal_max_side",
            "upscaling_generative_color_max_side",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.upscaling_generative_color_max_side == 0:
            raise ValueError("upscaling_generative_color_max_side must be > 0")
        if not 0 <= self.upscaling_generative_delivery_crf <= 51:
            raise ValueError("upscaling_generative_delivery_crf must be in [0, 51]")
        anchors = self.upscaling_generative_anchors
        if set(anchors) != {2, 4}:
            raise ValueError("upscaling_generative_anchors must define exactly the factors 2 and 4")
        nr_ceiling = 1.0 + self.upscaling_generative_nr_cap
        for factor, bands in anchors.items():
            for band in ("dists_similarity", "lpips_similarity", "temporal"):
                value = getattr(bands, band)
                if not (0.0 <= value.floor and value.anchor <= 1.0):
                    raise ValueError(f"upscaling_generative_anchors[{factor}].{band} must lie in [0, 1]")
            if not (0.0 <= bands.nr_ratio.floor and bands.nr_ratio.anchor <= nr_ceiling):
                raise ValueError(
                    f"upscaling_generative_anchors[{factor}].nr_ratio must lie in [0, 1 + nr_cap]"
                )

    def vmaf_floor(self, track: str) -> float:
        """Hard VMAF floor (0-100 scale) below which the item scores 0 for `track`.

        * upscaling: the spec gate ``vmaf/100 < vmaf_gate_upscaling`` -> floor = gate*100.
        * compression: ``threshold - compression_vmaf_band`` (spec: threshold - 5).
        """
        if track == TRACK_UPSCALING:
            return self.vmaf_gate_upscaling * 100.0
        threshold = self.vmaf_threshold(track)
        return threshold - self.compression_vmaf_band

    def vmaf_threshold(self, track: str) -> float:
        """Per-track scoring threshold on the 0-100 scale."""
        if track == TRACK_UPSCALING:
            return self.vmaf_gate_upscaling * 100.0
        if track not in self.vmaf_thresholds:
            raise KeyError(f"no vmaf threshold configured for track {track!r}")
        return self.vmaf_thresholds[track]
