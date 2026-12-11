"""Scoring one dubbing entry: from the request's three files to the score packet.

The request names the same three files as on every track, and for dubbing they are:

    reference     the item's scoring bundle (sealed): the script, the original dialogue,
                  the measurement of that dialogue, the music-and-effects stem when
                  there is one
    miner_input   the item's served bundle: what the entry was given
    output        the entry's voice track, in whatever format it chose

and its parameters come from the anchored manifest: the item's ``language``, the rule set
(``rules``, as JSON) and the measurement runtime the competition committed to
(``measure_runtime``). The steps:

1. **The item** (:func:`vidaio.scoring.dubbing_item.check_item`). Both bundles in the
   canonical form with the members of their side, the same script and dialogue in both,
   usable stems, and the measurement of the original made under this worker's runtime.
2. **The voice track.** The entry's file is decoded to the canonical voice track
   (:mod:`vidaio.scoring.dubbing_audio`).
3. **The measurement.** The vendored tool, in its own interpreter, one run at a time
   (:mod:`vidaio.scoring_worker.dubbing_backend`).
4. **The score.** The manifest's rules on the measured line values, held against the
   item's original (:mod:`vidaio.scoring.dubbing_formula`). The breakdown keeps every
   line's values, the original's, and the verdicts: that is what an auditor compares.

**Whose failure.** An entry controls its file and nothing else, and no file it can write
may stop the competition for everybody. So everything that depends on the entry's bytes
ends in a packet (score 0, a reason), and everything that does not is refused (the
validator's own material or machine; the authority retries, and nobody is zeroed):

* The item, the parameters, the runtime: the validator's. Refused.
* The yardstick. Before a worker scores anything on an item it measures the item's own
  original once and requires the item's sealed measurement, byte for byte. A worker
  that does not get it scores nothing on the item.
* The file's form (not WAV or FLAC, another rate, more than two channels, another
  sample size): the entry's, decided from the file's header by this worker's own code.
* A FLAC file the decoder fails on. How ffmpeg ended is never read: a file can make it
  end with any status, any words, or a signal. Whatever the ending, the same decoder is
  tried on the item's own dialogue stem and then on the entry's file again; a second
  failure is the entry's, and a decoder that fails on the item's stem is the validator's.
* The track has a sample that is not a finite number, no samples, or runs past the
  decode limit: the entry's.
* The tool fails on the track (it crashes, runs out of time, writes nothing usable).
  The worker then measures the item's own original again, fresh every time: nothing an
  earlier request showed is reused. When that gives the sealed bytes, the entry's track
  is run a second time, and a second failure is the entry's
  (``VOICE_TRACK_UNMEASURABLE``). When it does not, the failure is the validator's. A
  run that ran out of time is held against the entry only when the original took at
  most half of the time a run is given. An auditor who measures the same track without
  trouble disputes such a packet.
* A value of the entry that is not a finite number counts as not measured, which fails
  wherever the original has that value.
* The worker's own canonical track gone from its scratch before the tool read it: the
  worker's.

**Time follows the item.** One run of the tool may take a fixed part plus a number of
seconds per line of the script and per second of clip (the backend's settings; the tool
works line by line). A dubbing request's whole budget is a fixed part plus four such
runs: the run on the original a worker makes once per item, the entry's run, and after a
failure the original again and the entry again
(:meth:`DubbingScoring.request_budget_seconds`). The worker's one budget for every other
track's request is not used here: once the item is read, the request's deadline is set
from its size (:class:`RequestBudget`).

The finished mix is not made here. It is needed for the listening round and for
publication, for finalists only, and it does not enter the automatic score
(:mod:`vidaio.scoring_worker.dubbing_mixdown`).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from pydantic import ValidationError

from vidaio.core import log_fields
from vidaio.core.logging import get_logger
from vidaio.scoring.backends_real import (
    MediaOutputTooLarge,
    MediaToolError,
    MediaToolTimeout,
    MediaWorkCancelled,
    NotConfiguredError,
    _run,
    current_process_scope,
)
from vidaio.scoring.config import TRACK_DUBBING, ScoringConfig
from vidaio.scoring.dubbing_audio import (
    AUDIO_RATE,
    AudioFormatError,
    NonFiniteAudioError,
    VoiceFormatError,
    canonical_voice,
    decode_plan,
    decoded_bytes_bound,
    flac_decode_plan,
    read_wav_samples,
    voice_info,
    voice_track_recipe_digest,
    wav_info,
    write_float_wav,
)
from vidaio.scoring.dubbing_formula import DubbingRules, rules_digest, score_dubbing
from vidaio.scoring.dubbing_item import (
    MAX_ORIGINAL_BYTES,
    ORIGINAL_NAME,
    SCRIPT_NAME,
    BundleError,
    CheckedItem,
    ItemError,
    ScriptError,
    check_item,
    extract_members,
    normal_measures,
    original_measurement_bytes,
    read_member,
)
from vidaio.scoring.gates import ReasonCode, ValidityViolation
from vidaio.scoring.result import ItemScore, compose_item_score
from vidaio.scoring_worker.dubbing_backend import (
    DubbingCancelled,
    DubbingInputError,
    DubbingMeasureBackend,
    DubbingMeasurementError,
    DubbingRunFailed,
)
from vidaio.scoring_worker.dubbing_runtime import compose_runtime, runtime_digest
from vidaio.scoring_worker.inputs import InputSnapshot, ScoreRejected, ScratchLease
from vidaio.services.protocol import ScoreRequest

__all__ = [
    "AudioDecodeError",
    "AudioDecodeStalled",
    "AudioDecodeTooLarge",
    "AudioDecoder",
    "DubbingScoring",
    "FfmpegAudioDecoder",
    "RequestBudget",
    "canonical_voice_track",
    "current_request_budget",
    "decode_limit_seconds",
    "reproduce_original",
    "score_dubbing_request",
    "use_request_budget",
]

_LOG = get_logger("scoring-worker")
#: the clock a run is timed with (a test replaces it)
_clock = time.monotonic

#: A voice track may run this much past the clip (and at least as long again as the
#: clip) and still be decoded and measured, so that the rule on the track's length sees
#: its real length. Past that it is not decoded at all.
DECODE_SLACK_SECONDS = 30.0

#: The runs of the tool one request has to have time for: the run on the item's original
#: that a worker makes once per item before it scores anything on it, the entry's run,
#: and after a failure the original again and the entry again.
RUNS_PER_REQUEST = 4
#: The part of a dubbing request's budget that does not depend on the clip: the copies
#: of the two bundles and the entry's file, the item checks, the decodes.
DEFAULT_REQUEST_BASE_SECONDS = 300.0
#: A run that ran out of time is the entry's failure only when this worker measured the
#: item's own original in at most this share of the time a run is given.
TIMEOUT_PROOF_SHARE = 0.5
#: How many items a worker remembers having verified the original of.
_VERIFIED_ITEMS = 256
#: How often a waiting request looks at its deadline again (it can be moved once).
_BUDGET_POLL_SECONDS = 0.5


class RequestBudget:
    """How long one dubbing request may take, counted from when it was made.

    It starts at the worker's budget for any request and is set from the clip's length
    as soon as the item has been read (:func:`score_dubbing_request`, on the scoring
    thread). The request's own coroutine waits on it (:meth:`wait`). No other track has
    one: their requests keep the worker's single budget.
    """

    def __init__(self, seconds: float) -> None:
        self._started = time.monotonic()
        self._seconds = float(seconds)
        self._lock = threading.Lock()

    def set_seconds(self, seconds: float) -> None:
        """The whole budget from now on, still counted from the request's start."""
        with self._lock:
            self._seconds = float(seconds)

    @property
    def seconds(self) -> float:
        with self._lock:
            return self._seconds

    def remaining(self) -> float:
        return self.seconds - (time.monotonic() - self._started)

    async def wait(self, future: "asyncio.Future[Any]") -> Any:
        """The future's result, or ``TimeoutError`` once the budget is spent. The future
        itself is left running: the caller stops the work."""
        while True:
            remaining = self.remaining()
            if remaining <= 0:
                raise TimeoutError(f"the dubbing request ran past its {self.seconds:.0f} s")
            done, _pending = await asyncio.wait(
                {future}, timeout=min(remaining, _BUDGET_POLL_SECONDS)
            )
            if done:
                return future.result()


_request_budget = threading.local()


@contextlib.contextmanager
def use_request_budget(budget: RequestBudget | None):
    """Make ``budget`` the one :func:`score_dubbing_request` sets on this thread."""
    previous = getattr(_request_budget, "value", None)
    _request_budget.value = budget
    try:
        yield budget
    finally:
        _request_budget.value = previous


def current_request_budget() -> RequestBudget | None:
    return getattr(_request_budget, "value", None)


def decode_limit_seconds(clip: float) -> float:
    """The longest voice track that is decoded for a clip of this length."""
    return clip + max(DECODE_SLACK_SECONDS, clip)


class AudioDecodeError(RuntimeError):
    """The decoder ended without a result. How it ended (a status, a signal, what it
    wrote to its error stream) is NOT read to decide whose fault that was: a file can
    make ffmpeg end in any of those ways. The caller decides, by trying the decoder on
    a file of the validator's own."""


class AudioDecodeTooLarge(AudioDecodeError):
    """The decoded sound went past its size bound."""


class AudioDecodeStalled(AudioDecodeError):
    """The decoder did not finish in the time one decode is given."""


class AudioDecoder(Protocol):
    """The pinned ffmpeg, as far as this track uses it."""

    def decode(self, source: str, dest: str, *, max_seconds: float, max_bytes: int) -> None:
        """Decode one of an item's own stems (a WAV file) to 48 kHz float WAV. Raises
        :class:`AudioDecodeError` when the decoder ends without a result."""
        ...

    def decode_flac(
        self, source: str, dest: str, *, bits: int, max_seconds: float, max_bytes: int
    ) -> None:
        """Decode a FLAC voice track to PCM WAV of its own sample size, nothing changed.
        Raises :class:`AudioDecodeError` when the decoder ends without a result."""
        ...

    def identity(self) -> dict[str, Any]:
        """Which build decodes: part of the measurement runtime commitment."""
        ...


class _DecodeFailed(MediaToolError):
    pass


class _DecodeTimeout(_DecodeFailed, MediaToolTimeout):
    pass


class _DecodeTooLarge(_DecodeFailed, MediaOutputTooLarge):
    pass


class FfmpegAudioDecoder:
    """The shipped decoder: the pinned ffmpeg on the plans of
    :mod:`vidaio.scoring.dubbing_audio`."""

    def __init__(self, ffmpeg_path: str = "ffmpeg", *, timeout: float = 120.0) -> None:
        self._ffmpeg = ffmpeg_path
        self._timeout = timeout
        self._identity: dict[str, Any] | None = None

    def identity(self) -> dict[str, Any]:
        """The build's own account of itself (``ffmpeg -version``: version, compiler,
        configuration, library versions) and its digest."""
        if self._identity is None:
            try:
                done = _run(
                    [self._ffmpeg, "-hide_banner", "-version"],
                    timeout=self._timeout,
                    decode_errors="replace",
                )
            except MediaToolError as exc:
                raise NotConfiguredError(f"ffmpeg is not available: {exc}") from exc
            text = done.stdout.strip()
            self._identity = {
                "tool": "ffmpeg",
                "version": text.splitlines()[0] if text else "unknown",
                "build_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        return self._identity

    def decode(self, source: str, dest: str, *, max_seconds: float, max_bytes: int) -> None:
        self._run(decode_plan(source, dest, max_seconds=max_seconds), dest, max_bytes)

    def decode_flac(
        self, source: str, dest: str, *, bits: int, max_seconds: float, max_bytes: int
    ) -> None:
        plan = flac_decode_plan(source, dest, bits=bits, max_seconds=max_seconds)
        self._run(plan, dest, max_bytes)

    def _run(self, argv: list[str], dest: str, max_bytes: int) -> None:
        argv[0] = self._ffmpeg
        try:
            _run(
                argv,
                timeout=self._timeout,
                error_cls=_DecodeFailed,
                timeout_cls=_DecodeTimeout,
                output_limit=(dest, max_bytes),
                oversize_cls=_DecodeTooLarge,
                # an entry's file decides what ffmpeg prints: never a decoding error here
                decode_errors="replace",
            )
        except _DecodeTooLarge as exc:
            raise AudioDecodeTooLarge(str(exc)) from exc
        except _DecodeTimeout as exc:
            raise AudioDecodeStalled(f"no result in {self._timeout:.0f} s") from exc
        except _DecodeFailed as exc:
            if "binary not found" in str(exc):
                # there is no decoder at all: nothing was tried on anybody's file
                raise NotConfiguredError(f"ffmpeg is not available: {exc}") from exc
            # ffmpeg's own words name this worker's private paths: they go to the log,
            # and a packet gets one fixed sentence (a packet holds no host path). They
            # are not read: every ending is the same to the caller.
            _LOG.info(
                "an audio file did not decode",
                extra=log_fields(detail=(exc.stderr or "").strip()[-400:]),
            )
            raise AudioDecodeError("ffmpeg ended without decoding the file") from exc


@dataclass(frozen=True)
class DubbingScoring:
    """What the worker scores a dubbing request with: the measurement tool and the
    decoder, which together are the runtime a competition commits to."""

    measure: DubbingMeasureBackend
    decoder: AudioDecoder
    #: the fixed part of a request's budget (``scoring_worker.dubbing.request_base_seconds``)
    request_base_seconds: float = DEFAULT_REQUEST_BASE_SECONDS
    #: the share of one run's time an item's original may take when the item is brought
    #: in (``scoring_worker.dubbing.ingest_original_max_share``)
    ingest_original_max_share: float = 0.3
    _state: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    _guard: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)

    def runtime_attestation(self) -> dict[str, Any]:
        """The whole runtime commitment's preimage (dubbing_runtime.py)."""
        with self._guard:
            if "attestation" not in self._state:
                self._state["attestation"] = compose_runtime(
                    self.measure.runtime_attestation(), self.decoder.identity()
                )
                self._state["commitment"] = runtime_digest(self._state["attestation"])
            return self._state["attestation"]

    def runtime_commitment(self) -> str:
        """The digest a dubbing manifest anchors as ``dubbing.measure_runtime``."""
        self.runtime_attestation()
        return self._state["commitment"]

    def run_seconds(self, clip_seconds: float | None, lines: int | None = None) -> float:
        """How long one run of the tool may take on an item of this size (its script's
        lines and its clip's length)."""
        return float(self.measure.time_allowance(clip_seconds, lines))

    def request_budget_seconds(self, clip_seconds: float | None, lines: int | None = None) -> float:
        """How long a whole scoring request for an item of this size may take: the
        fixed part and :data:`RUNS_PER_REQUEST` runs."""
        return self.request_base_seconds + RUNS_PER_REQUEST * self.run_seconds(clip_seconds, lines)

    def verified(self, key: tuple[str, str]) -> bool:
        """Whether this worker has measured an item's original and found it equal to the
        item's sealed measurement (``key``: the scoring bundle's digest and the runtime).
        Only that is remembered: what a failing entry showed is never kept for another."""
        with self._guard:
            return key in self._state.setdefault("verified", {})

    def remember_verified(self, key: tuple[str, str]) -> None:
        with self._guard:
            kept = self._state.setdefault("verified", {})
            kept[key] = True
            while len(kept) > _VERIFIED_ITEMS:
                kept.pop(next(iter(kept)))


def _param_text(params: Mapping[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise ScoreRejected(422, {"error": "invalid_param", "param": key, "value": str(value)})
    return value


def _refuse_item(detail: str, *, field: str = "reference") -> ScoreRejected:
    """The validator's own item cannot be used: never an entry's fault."""
    return ScoreRejected(
        422, {"error": "dubbing_item_unusable", "field": field, "detail": detail[:400]}
    )


def _cancelled_probe() -> Callable[[], bool] | None:
    scope = current_process_scope()
    return (lambda: scope.cancelled) if scope is not None else None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_flac_entry(
    decoder: AudioDecoder,
    source: str,
    raw: Path,
    *,
    bits: int,
    limit: float,
    bound: int,
    control: str | None,
    tmp: Path,
) -> AudioDecodeError | None:
    """Decode an entry's FLAC file. ``None`` when it decoded; else the failure that is
    the entry's own.

    However the decoder ended on the entry's file (a status, a signal, no end at all),
    the failure is the entry's only after the same decoder has decoded ``control`` (a
    sound file of the item itself) and failed on the entry's file a second time. A
    decoder that fails on the control says nothing about the entry: that is the
    validator's, and raises a media-tool error."""

    def attempt() -> AudioDecodeError | None:
        with contextlib.suppress(OSError):
            raw.unlink()
        try:
            # a second past the limit: a track that reaches it is then seen to be over it
            decoder.decode_flac(source, str(raw), bits=bits, max_seconds=limit + 1.0, max_bytes=bound)
        except AudioDecodeError as exc:
            return exc
        return None

    first = attempt()
    if first is None or control is None:
        return first
    proof = tmp / "decoder-proof.wav"
    try:
        seconds = wav_info(control).seconds + 1.0
        decoder.decode(
            control, str(proof), max_seconds=seconds, max_bytes=decoded_bytes_bound(seconds)
        )
    except (AudioDecodeError, AudioFormatError, OSError) as exc:
        raise MediaToolError(
            f"the decoder failed on the item's own dialogue stem ({type(exc).__name__})",
            argv=["ffmpeg"],
        ) from exc
    finally:
        with contextlib.suppress(OSError):
            proof.unlink()
    return attempt()


def canonical_voice_track(
    decoder: AudioDecoder,
    source: str,
    tmp: Path,
    *,
    clip: float,
    lease: ScratchLease | None = None,
    control: str | None = None,
) -> tuple[Path | None, ValidityViolation | None, dict[str, float | int | str | None]]:
    """Turn an entry's file into the canonical voice track (``tmp/voice.wav``), by the
    recipe of :mod:`vidaio.scoring.dubbing_audio`.

    Returns (the track, None, facts) or (None, why the entry failed, facts). ``clip`` is
    the clip's length in seconds; ``lease`` accounts the scratch of a worker request
    (the mix, made outside a request, passes none); ``control`` is a sound file of the
    item itself that the decoder is tried on before a failure is laid at the entry's
    door. A WAV file never reaches the decoder; a FLAC file does."""
    limit = decode_limit_seconds(clip)
    facts: dict[str, float | int | str | None] = {}
    reserved = 0

    def reserve(nbytes: int, kind: str) -> None:
        nonlocal reserved
        if lease is not None:
            lease.reserve_generated(kind=kind, nbytes=nbytes)
            reserved += nbytes

    def failed(
        code: ReasonCode, detail: str, **numbers: float
    ) -> tuple[None, ValidityViolation, dict]:
        if lease is not None and reserved:
            lease.refund_generated(reserved)
        return None, ValidityViolation(code=code, detail=detail, **numbers), facts

    def too_long() -> tuple[None, ValidityViolation, dict]:
        return failed(
            ReasonCode.VOICE_TRACK_TOO_LONG,
            f"the voice track is longer than {limit:.1f} s (the clip is {clip:.1f} s)",
            limit=limit,
        )

    try:
        info = voice_info(source)
    except VoiceFormatError as exc:
        return failed(ReasonCode.VOICE_TRACK_FORMAT, str(exc))
    except OSError as exc:
        # the worker's own copy of the entry's file cannot be read: ours
        raise MediaToolError(f"the voice track's copy is unreadable: {exc}", argv=["read"]) from exc
    if info.container == "wav" and not info.frames:
        return failed(ReasonCode.VOICE_TRACK_EMPTY, "the voice track holds no sound")
    if info.seconds is not None and info.seconds > limit:
        return too_long()

    raw = tmp / "voice-decoded.wav"
    try:
        if info.container == "wav":
            samples, _header = read_wav_samples(source)
        else:
            bound = decoded_bytes_bound(limit + 1.0)
            reserve(bound, "dubbing_voice_decode")
            try:
                failure = _decode_flac_entry(
                    decoder, source, raw, bits=info.bits, limit=limit, bound=bound,
                    control=control, tmp=tmp,
                )  # fmt: skip
            except BaseException:
                with contextlib.suppress(OSError):
                    raw.unlink()
                if lease is not None and reserved:
                    lease.refund_generated(reserved)
                raise
            if isinstance(failure, AudioDecodeTooLarge):
                return too_long()
            if failure is not None:
                how = (
                    "did not finish with it in the time one decode is given"
                    if isinstance(failure, AudioDecodeStalled)
                    else "ended without decoding it"
                )
                return failed(
                    ReasonCode.VOICE_TRACK_UNDECODABLE,
                    f"the voice track does not decode: the pinned ffmpeg {how}, twice, and "
                    "decoded the item's own dialogue in between",
                )
            samples, header = read_wav_samples(raw)
            if header.rate != AUDIO_RATE or header.channels != info.channels:
                return failed(
                    ReasonCode.VOICE_TRACK_UNDECODABLE,
                    "the voice track does not decode to what its header says it holds",
                )
    except (AudioFormatError, OSError) as exc:
        if lease is not None and reserved:
            lease.refund_generated(reserved)
        # a file this worker wrote or copied cannot be read back: ours, not the entry's
        raise MediaToolError(f"the voice track's samples are unreadable: {exc}", argv=["read"]) from exc
    finally:
        with contextlib.suppress(OSError):
            raw.unlink()
    if len(samples) < 1:
        return failed(ReasonCode.VOICE_TRACK_EMPTY, "the voice track holds no sound")
    if len(samples) / AUDIO_RATE > limit:
        return too_long()
    try:
        mono = canonical_voice(samples)
    except NonFiniteAudioError:
        return failed(
            ReasonCode.VOICE_TRACK_NOT_FINITE,
            "the voice track holds a sample that is not a finite number",
        )
    voice = tmp / "voice.wav"
    track_bytes = len(mono) * 4 + 64
    if lease is not None:
        lease.reserve_generated(kind="dubbing_voice_track", nbytes=track_bytes)
    write_float_wav(voice, mono, AUDIO_RATE)
    if lease is not None and reserved:
        lease.refund_generated(reserved)
    facts.update(
        {
            "dub_voice_seconds": round(len(mono) / AUDIO_RATE, 6),
            "dub_voice_channels": int(info.channels),
            # the canonical track's own digest: the same on every machine, since no
            # step of the recipe resamples or decodes a lossy codec
            "dub_voice_sha256": _file_sha256(voice),
        }
    )
    return voice, None, facts


def reproduce_original(
    scoring: DubbingScoring,
    *,
    script: str,
    sealed: bytes,
    runtime: str,
    time_limit: float,
    cancelled: Callable[[], bool] | None,
) -> tuple[str | None, str, float]:
    """Measure the item's own original now and compare it with the item's sealed
    measurement, byte for byte. Returns ``(None, "", seconds)`` when this worker
    reproduces it, with how long the run took; else which refusal it is
    (``dubbing_measurement_failed``: the tool did not measure it at all;
    ``dubbing_original_mismatch``: it measured something else) and why. Nothing is kept:
    every call measures."""
    started = _clock()
    try:
        measured = scoring.measure.measure_original(
            script=script, cancelled=cancelled, time_limit=time_limit
        )
        fresh = original_measurement_bytes(measured, measure_runtime=runtime)
    except DubbingCancelled:
        raise
    except (DubbingInputError, ScriptError) as exc:
        return (
            "dubbing_measurement_failed",
            f"the item's own original could not be measured: {exc}",
            0.0,
        )
    seconds = _clock() - started
    if fresh != sealed:
        return (
            "dubbing_original_mismatch",
            "this worker does not measure the item's own original as the item's sealed "
            "measurement states it",
            seconds,
        )
    return None, "", seconds


def score_dubbing_request(
    request: ScoreRequest,
    *,
    scoring: DubbingScoring | None,
    scoring_config: ScoringConfig,
    backend_versions: Mapping[str, str],
    tmp: Path,
    snapshot: InputSnapshot,
    scorer_version: str,
    lease: ScratchLease,
) -> ItemScore:
    """Score one dubbing request (module docstring). Every path read is one of the
    worker's private snapshot copies. A request budget made known on this thread
    (:func:`use_request_budget`) is set from the clip's length once the item is read."""
    if request.track != TRACK_DUBBING:
        raise ValueError("score_dubbing_request scores the dubbing track only")
    if scoring is None:
        raise NotConfiguredError("dubbing measurement backend is not configured")
    params = request.params
    language = _param_text(params, "language")
    wanted_runtime = _param_text(params, "measure_runtime")
    try:
        rules = DubbingRules.model_validate_json(_param_text(params, "rules"))
    except ValidationError as exc:
        raise ScoreRejected(
            422, {"error": "dubbing_rules_invalid", "detail": str(exc)[:400]}
        ) from exc
    try:
        own_runtime = scoring.runtime_commitment()
    except DubbingInputError as exc:
        raise NotConfiguredError(str(exc)) from exc
    if wanted_runtime != own_runtime:
        # as with scorer_version: a competition that committed to runtime X must never
        # collect packets measured under runtime Y
        raise ScoreRejected(
            409,
            {
                "error": "dubbing_runtime_mismatch",
                "requested": wanted_runtime,
                "measure_runtime": own_runtime,
            },
        )
    cancelled = _cancelled_probe()

    # 1) the item: the validator's own material
    scoring_bundle = snapshot.reference.path
    served_bundle = snapshot.miner_input.path
    try:
        item: CheckedItem = check_item(served_bundle, scoring_bundle, cancelled=cancelled)
    except InterruptedError as exc:
        raise MediaWorkCancelled(str(exc)) from exc
    except ItemError as exc:
        raise _refuse_item(
            str(exc), field="reference" if exc.side == "scoring" else "miner_input"
        ) from exc
    script = item.script
    if script.language != language:
        raise ScoreRejected(
            422,
            {
                "error": "dubbing_language_mismatch",
                "field": "reference",
                "detail": f"the script is in {script.language!r}, the item commits {language!r}",
            },
        )
    if item.original["measure_runtime"] != own_runtime:
        raise ScoreRejected(
            422,
            {
                "error": "dubbing_original_stale",
                "field": "reference",
                "detail": "the item's original was measured under another runtime than the "
                "one the competition commits to",
            },
        )
    wanted = (SCRIPT_NAME, *script.dialogue_members)
    lease.reserve_generated(
        kind="dubbing_item", nbytes=sum(item.scoring_members[name].size for name in wanted)
    )
    item_dir = tmp / "item"
    try:
        files = extract_members(scoring_bundle, item_dir, wanted, cancelled=cancelled)
        sealed = read_member(scoring_bundle, ORIGINAL_NAME, max_bytes=MAX_ORIGINAL_BYTES)
    except InterruptedError as exc:
        raise MediaWorkCancelled(str(exc)) from exc
    except (BundleError, ScriptError, OSError) as exc:
        raise _refuse_item(str(exc)) from exc
    clip = item.seconds
    lines = len(script.lines)
    # from here on the item's size is known: the request's deadline follows it
    budget = current_request_budget()
    if budget is not None:
        budget.set_seconds(scoring.request_budget_seconds(clip, lines))
    time_limit = scoring.run_seconds(clip, lines)

    def original_now() -> tuple[str | None, str, float]:
        return reproduce_original(
            scoring, script=str(files[SCRIPT_NAME]), sealed=sealed, runtime=own_runtime,
            time_limit=time_limit, cancelled=cancelled,
        )  # fmt: skip

    # the yardstick is sealed with the item, and a sealed file is only a claim: this
    # worker measures the item's original itself, once per item and runtime, before it
    # scores anything on the item, and goes on only when it gets the sealed bytes
    key = (snapshot.reference.digest, own_runtime)
    if not scoring.verified(key):
        try:
            refusal, why, _seconds = original_now()
        except DubbingCancelled as exc:
            raise MediaWorkCancelled(str(exc)) from exc
        if refusal is not None:
            raise ScoreRejected(422, {"error": refusal, "field": "reference", "detail": why[:400]})
        scoring.remember_verified(key)

    metrics: dict[str, float | int | str | None] = {
        "dub_language": language,
        "dub_measure_runtime": own_runtime,
        "dub_rules_digest": rules_digest(rules),
        "dub_original_sha256": hashlib.sha256(sealed).hexdigest(),
        "dub_lines": len(script.lines),
        "dub_clip_seconds": round(clip, 6),
    }

    def packet(*, gate_passed: bool, violations: list[ValidityViolation], breakdown) -> ItemScore:
        return compose_item_score(
            item_id=request.item_id,
            challenge_id=request.challenge_id,
            track=request.track,
            gate_passed=gate_passed,
            violations=violations,
            breakdown=breakdown,
            config=scoring_config,
            miner_hotkey=request.miner_hotkey,
            # the digest of the bytes that were measured (the private copy)
            content_digest=snapshot.output.digest,
            metrics=metrics,
            backend_versions=dict(backend_versions),
            canonicalization_plan_digest=voice_track_recipe_digest(),
            scorer_version=scorer_version,
        )

    def entrys_failure(code: ReasonCode, detail: str) -> ItemScore:
        violation = ValidityViolation(code=code, detail=detail)
        return packet(gate_passed=False, violations=[violation], breakdown=None)

    # 2) the entry's voice track
    voice, violation, facts = canonical_voice_track(
        scoring.decoder,
        snapshot.output.path,
        tmp,
        clip=clip,
        lease=lease,
        control=str(files[script.dialogue_members[0]]),
    )
    metrics.update(facts)
    if violation is not None or voice is None:
        return packet(gate_passed=False, violations=[violation], breakdown=None)

    # 3) the measurement. When a run fails, the worker shows what it can do NOW: it
    #    measures the item's original again (nothing an earlier request showed is
    #    reused), and only when that gives the sealed bytes does it try the entry's
    #    track a second time. A second failure is then the entry's.
    def run_entry() -> dict[str, Any]:
        return scoring.measure.measure(
            script=str(files[SCRIPT_NAME]), voice_track=str(voice), cancelled=cancelled,
            time_limit=time_limit,
        )  # fmt: skip

    def too_slow_here(failure: DubbingRunFailed, original_seconds: float) -> None:
        # a run that ran out of time says something about the track only when the time
        # was ample for this machine: the item's own original has to fit in half of it
        if failure.kind == "timed_out" and original_seconds > TIMEOUT_PROOF_SHARE * time_limit:
            raise ScoreRejected(
                422,
                {
                    "error": "dubbing_measurement_failed",
                    "detail": (
                        f"{failure}; this worker took {original_seconds:.0f} s for the item's "
                        f"own original, over half of the {time_limit:.0f} s a run is given: "
                        "the time is too short for this machine to hold a track's run "
                        "against the entry"
                    )[:400],
                },
            ) from failure

    try:
        try:
            measures = run_entry()
        except DubbingRunFailed as first:
            _LOG.warning(
                "a dubbing measurement failed",
                extra=log_fields(item_id=request.item_id, kind=first.kind, detail=str(first)[:300]),
            )
            refusal, why, original_seconds = original_now()
            if refusal is not None:
                raise ScoreRejected(
                    422,
                    {"error": "dubbing_measurement_failed", "detail": f"{first}; {why}"[:400]},
                ) from first
            too_slow_here(first, original_seconds)
            try:
                measures = run_entry()
            except DubbingRunFailed as second:
                too_slow_here(second, original_seconds)
                metrics.update({"dub_tool_failure": second.kind, "dub_measure_attempts": 2})
                did = {
                    "crashed": "ended with an error",
                    "timed_out": "did not finish in the time a run is given",
                    "no_output": "wrote nothing usable",
                }.get(second.kind, "failed")
                return entrys_failure(
                    ReasonCode.VOICE_TRACK_UNMEASURABLE,
                    f"the measurement tool {did} on this voice track, twice, and between "
                    "the two runs measured the item's own original dialogue as it was "
                    "measured when the item was sealed",
                )
    except DubbingCancelled as exc:
        raise MediaWorkCancelled(str(exc)) from exc
    except DubbingMeasurementError as exc:
        # the canonical track was there a moment ago (this request wrote it, with
        # samples in it): if the tool's backend no longer finds it, this worker lost it
        raise MediaToolError(
            f"the worker's canonical voice track was lost before it was measured: {exc}",
            argv=["measure"],
        ) from exc
    except DubbingInputError as exc:
        # the tool cannot be started, or did not run under the committed runtime: never
        # the entry. Refused, so the authority skips the item instead of zeroing it.
        raise ScoreRejected(
            422, {"error": "dubbing_measurement_failed", "detail": str(exc)[:400]}
        ) from exc

    # the run measured the item's dialogue too (every line as the actor spoke it): it has
    # to be what the item's sealed measurement says, or this worker is not measuring as
    # the item was measured
    try:
        own = normal_measures({"clip": measures.get("clip"), "lines": measures.get("lines")})
    except ScriptError:
        own = None  # a number that is not finite where the sealed file holds a finite one
    if own is None or own["clip"] != item.original["clip"] or own["lines"] != item.original["lines"]:
        raise ScoreRejected(
            422,
            {
                "error": "dubbing_original_mismatch",
                "detail": "this worker measures the item's own dialogue otherwise than the "
                "item's sealed measurement of it",
            },
        )

    # 4) the score
    try:
        breakdown = score_dubbing(
            measures=measures,
            entry=measures["entries"]["entry"],
            original=item.original,
            rules=rules,
            runtime=own_runtime,
        )
    except (KeyError, TypeError, ValueError) as exc:
        # rules that apply to no line of the item, or an output the rules cannot read:
        # the item's and the rules', decided by the original, never by the entry
        raise ScoreRejected(
            422, {"error": "dubbing_unscorable", "detail": str(exc)[:400]}
        ) from exc
    metrics.update(
        {"dub_measure_version": breakdown.measure_version, "final_score": breakdown.final}
    )
    return packet(gate_passed=True, violations=[], breakdown=breakdown)
