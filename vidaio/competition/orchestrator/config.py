"""Orchestrator configuration — the `orchestrator:` section of config/default.yaml.

Every boundary the orchestrator crosses (build, batch exec, probe, scoring HTTP)
is bounded here (spec §14: every boundary bounded; an unbounded await is a bug),
and every retry budget is finite — exhaustion HALTS the competition's pipeline
work with a CRITICAL log, it never fails the competition (systemic infra blocker
halts, spec §14 failure-recovery row).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from vidaio.chain.anchor_receipt import (
    DEFAULT_ANCHOR_RECEIPT_POLL_SECONDS,
    DEFAULT_ANCHOR_RECEIPT_TIMEOUT_SECONDS,
)


class GitHostCredential(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(default="x-access-token", min_length=1)
    token: SecretStr


class OrchestratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Main loop cadence: engine.tick + the running competition's phase work.
    tick_seconds: float = Field(default=5.0, gt=0)

    # ---- bounded timeouts (seconds) -------------------------------------------
    #: One contender image build (MINING.md promises 30 minutes; large model images
    #: need it).
    build_timeout_seconds: float = Field(default=1800.0, gt=0)
    #: Measuring a built image's size in a trusted CPU sandbox (the anchored
    #: ``container_size_limit_gb`` check, Modal only). Images near the 40 GB cap take
    #: minutes to walk; an image that cannot be walked within this bound fails the
    #: contender's build as oversize (too many files).
    image_measure_timeout_seconds: float = Field(default=1200.0, gt=0)
    batch_timeout_seconds: float = Field(default=900.0, gt=0)
    probe_timeout_seconds: float = Field(default=120.0, gt=0)
    #: One /score call to the scoring worker. Above the worker's own request_timeout
    #: (1800 s) plus its slot wait, so the worker's typed 504 arrives before this fires.
    scoring_timeout_seconds: float = Field(default=1900.0, gt=0)
    #: One /score call for a DUBBING item, which follows the item's size instead: this
    #: fixed part plus this many seconds per line of the script and per second of clip.
    #: The worker gives such a request 1500 s + 480 s per line + 20 s per second of clip
    #: by default (scoring_worker.dubbing, vidaio/scoring_worker/config.py); these have to
    #: be at or above the worker's, so that its typed 504 arrives before this fires. No
    #: other track reads them.
    #: A dubbing competition's listening round: the ffmpeg the orchestrator renders the
    #: finalists' mixes with (the scoring worker's pinned build) and how long one decode
    #: may take. No other track reads them.
    listening_ffmpeg_path: str = "ffmpeg"
    listening_decode_timeout_seconds: float = Field(default=120.0, gt=0)
    dubbing_scoring_timeout_base_seconds: float = Field(default=1600.0, gt=0)
    dubbing_scoring_timeout_per_line: float = Field(default=480.0, ge=0)
    dubbing_scoring_timeout_per_clip_second: float = Field(default=20.0, ge=0)

    # ---- retry budgets (attempts, incl. the first) -----------------------------
    build_retry_attempts: int = Field(default=2, ge=1)
    batch_retry_attempts: int = Field(default=2, ge=1)
    scoring_retry_attempts: int = Field(default=3, ge=1)
    retry_base_delay_seconds: float = Field(default=0.5, gt=0)
    retry_max_delay_seconds: float = Field(default=30.0, gt=0)

    #: A batch may be requeued at most this many times after its in-step retry
    #: budget is exhausted; beyond it the pipeline HALTS (never fails) with a
    #: CRITICAL log and an `orchestrator_halted` event.
    max_batch_requeues: int = Field(default=3, ge=0)
    #: A batch whose Sandbox was terminated outside the solution (SANDBOX_TERMINATED,
    #: e.g. a platform preemption) is rerun on a fresh Sandbox at most this many times,
    #: then scored as a contender fault. These reruns never use the infra requeue
    #: budget above and never halt the pipeline.
    max_sandbox_terminated_reruns: int = Field(default=2, ge=0)
    #: Evaluation batches run concurrently up to this many at a time. Managed GPU
    #: backends give every sandbox its own GPU, so >1 only shortens the evaluation;
    #: keep 1 on a self-hosted GPU host (remote_docker) so contenders never share a
    #: device. Process configuration, never anchored: it may change mid-competition.
    evaluation_parallel_batches: int = Field(default=1, ge=1, le=32)

    # ---- contender execution / repository composition -------------------------
    #: The model default remains dependency-free for unit tests and report-mode
    #: callers.  The shipped production YAML explicitly selects ``modal``; both
    #: report overlays explicitly select ``docker``.  Production startup refuses
    #: Docker, and Modal startup refuses report mode, so neither path can silently
    #: drift onto the other execution boundary.
    sandbox_backend: Literal["docker", "modal", "remote_docker"] = "docker"

    #: Fallback GPU sandbox: an operator-owned GPU host whose Docker daemon is reached
    #: through an SSH forward (runners/remote_docker_runner.py).  Selecting it on a
    #: running competition makes the orchestrator rebuild every built contender on
    #: that host and rerun the whole evaluation matrix there (docs/COMPETITIONS.md).
    remote_docker_ssh_target: str = ""
    remote_docker_ssh_key_path: str = ""
    remote_docker_known_hosts_path: str = ""
    remote_docker_tunnel_port: int = Field(default=23750, ge=1024, le=65535)
    #: ``docker run --gpus`` value (``all`` or ``device=0``...).
    remote_docker_gpus: str = "all"
    #: The GPU model the host must report (``L40S``, ``A100``...); it must also be
    #: committed in the manifest's ``allowed_gpus``.
    remote_docker_expected_gpu: str = ""
    #: Trusted, digest-pinned image used only to fill/drain sandbox volumes.
    remote_docker_helper_image: str = (
        "python:3.13-slim-bookworm@sha256:"
        "00faa2debb87529f9f0764e9491d8ba400a3678976616c3bd7cb193745ac20d1"
    )
    remote_docker_volume_poll_seconds: float = Field(default=5.0, ge=1.0)

    #: Create-only Modal identity.  All four values stay empty in the schema so
    #: merely importing/constructing config can never contact a remote GPU.  A
    #: Bittensor orchestrator must receive fresh, unique ``vidaio-next-*`` values
    #: plus the exact confirmation before the runtime constructor is called.
    modal_environment_name: str = ""
    modal_app_name: str = ""
    modal_run_label: str = ""
    modal_creation_confirmation: str = ""
    #: Process default / fallback Modal GPU string (Modal's exact names, e.g. ``L4``,
    #: ``A100-80GB``). A competition requests the GPU its anchored manifest names:
    #: exactly one ``allowed_gpus`` entry is that GPU; with several entries this value
    #: is used when it is one of them (else creation is refused).
    modal_gpu: str = "L4"
    modal_cpu: float = Field(default=2.0, gt=0)
    modal_memory_mb: int = Field(default=8192, ge=256)
    modal_sandbox_lifetime_seconds: int = Field(
        default=23 * 3600 + 30 * 60, ge=60, le=23 * 3600 + 30 * 60
    )
    modal_idle_timeout_seconds: int = Field(default=300, ge=1)
    modal_snapshot_ttl_seconds: int = Field(default=3600, ge=1)
    modal_max_output_entries: int = Field(default=4096, ge=1)

    #: Production materializes each independently enrolled HTTPS repository into
    #: a new private checkout, verifies its exact commit and tree, and removes it
    #: after use.  SecretStr keeps validation/repr paths from exposing the token;
    #: Git receives it only through a child-private askpass environment.
    git_read_only_token: SecretStr = SecretStr("")
    git_username: str = "x-access-token"
    git_allowed_hosts: tuple[str, ...] = ("github.com",)
    #: Optional per-host read-only credentials, ``{host: {username, token}}``. A host
    #: without an entry uses ``git_username`` / ``git_read_only_token``. Inject with
    #: VIDAIO__ORCHESTRATOR__GIT_HOST_CREDENTIALS (JSON); never commit tokens.
    git_host_credentials: dict[str, "GitHostCredential"] = Field(default_factory=dict)
    git_executable: str = "git"
    git_checkout_timeout_seconds: float = Field(default=180.0, gt=0)
    git_checkout_max_bytes: int = Field(default=512 * 1024 * 1024, gt=0)
    git_log_max_bytes: int = Field(default=1024 * 1024, gt=0)
    git_poll_seconds: float = Field(default=0.1, gt=0)

    #: REPORT MODE ONLY: directory whose sub-directories are contender repositories,
    #: addressed as ``https://<allowed host>/<name>.git``. Lets a chainless rehearsal use
    #: the real enrollment surface without a Git server. Ignored on a real chain.
    report_repo_root: Path | None = None

    # ---- docker sandbox resource limits ----------------------------------------
    sandbox_memory: str = "2g"
    sandbox_cpus: float = Field(default=1.0, gt=0)
    sandbox_tmpfs_size: str = "256m"
    sandbox_pids_limit: int = Field(default=256, ge=16)

    # ---- bounded sandbox output ----------------------
    #: Per-output and per-batch byte caps on what a contender may write to /output.
    #: Enforced by a HOST-side watchdog DURING the run (the container is killed the
    #: moment the batch cap is crossed) and re-checked after it — a contender can
    #: never fill the validator's disk. Crossing a cap is a CONTENDER fault: that
    #: contender is zero-scored, the competition continues.
    sandbox_output_max_bytes: int = Field(default=512 * 1024 * 1024, gt=0)
    sandbox_batch_output_max_bytes: int = Field(default=2 * 1024 * 1024 * 1024, gt=0)
    #: Cap on captured container stdout/stderr (another host-disk vector).
    sandbox_log_max_bytes: int = Field(default=8 * 1024 * 1024, gt=0)
    #: How often the watchdog measures /output while the container runs.
    sandbox_output_poll_seconds: float = Field(default=0.25, gt=0)
    #: Cap on a contender submission tarball (the FINALIZING_SUBMISSIONS backup).
    submission_backup_max_bytes: int = Field(default=512 * 1024 * 1024, gt=0)

    # ---- control API --------------------------------
    #: Bearer token for the control API. EMPTY DISABLES THE API entirely (fail
    #: closed): an unauthenticated competition-control surface would let anyone
    #: create competitions, enroll contenders and anchor commitments.
    control_token: str = ""
    control_host: str = "127.0.0.1"
    control_port: int = 8500

    # ---- public competitions API (discovery + self-signed enrollment) -----------
    #: Token-free surface miners reach (see orchestrator/public_api.py). Enrollment
    #: on it is refused unless registry-backed hotkey auth runs in ``enforce``.
    #: Put it behind the deployment's TLS reverse proxy; set
    #: ``public_trust_forwarded_for`` only when that proxy is the sole client.
    public_enabled: bool = False
    public_host: str = "127.0.0.1"
    public_port: int = 8510
    public_enroll_limit_per_hour: int = Field(default=12, ge=1)
    public_read_limit_per_minute: int = Field(default=120, ge=1)
    public_trust_forwarded_for: bool = False
    #: Signed ``GET /v1/competitions/{id}/entry`` reads, per client address and per
    #: hotkey (enroll and withdraw share ``public_enroll_limit_per_hour``).
    public_entry_limit_per_hour: int = Field(default=120, ge=1)

    #: When finalization starts, re-read every ENROLLED entry's alpha stake from the
    #: chain registry the public API uses and REJECT entries below the enrollment
    #: floor (an unreadable registry halts, rejecting nobody). Before the deadline
    #: the fetch check warns with ``stake_below_floor``.
    enrollment_stake_recheck_enabled: bool = True

    # ---- pre-deadline entry checks (warn only; see orchestrator/entries.py) -----
    #: While ENROLLING, fetch every entry through the production checkout (the real
    #: reader credentials) and record what would lose it: an unreadable repository,
    #: a missing commit, a tree mismatch, an unsafe tree, no Dockerfile/LICENSE/
    #: LICENSES.md, a tree over the cap. Never rejects and never halts. One checkout
    #: per tick, off the event loop.
    enrollment_precheck_enabled: bool = True
    #: Re-check cadence for an unchanged entry; a new or replaced version is checked
    #: on the next free tick.
    enrollment_precheck_interval_seconds: float = Field(default=6 * 3600.0, gt=0)
    #: Cadence inside the final window before the deadline (and after it, until
    #: finalization).
    enrollment_precheck_final_interval_seconds: float = Field(default=3600.0, gt=0)
    enrollment_precheck_final_window_seconds: float = Field(default=24 * 3600.0, ge=0)
    #: One trial build of each entry version that passed its fetch check, on the SAME
    #: builder BUILDING uses (runner.build), before the deadline. Warns only: no
    #: status change, no image binding, no commitment. Off unless set: on Modal it
    #: acquires the renewable runtime, which the idle release drops afterwards.
    enrollment_trial_build_enabled: bool = False
    #: Completed (ok/failed) trial builds per entry per rolling 24 h.
    enrollment_trial_build_daily_cap: int = Field(default=4, ge=1)
    #: After a trial build could not run on OUR side, wait this long before any
    #: trial build is tried again.
    enrollment_trial_build_retry_seconds: float = Field(default=1800.0, gt=0)

    #: In-step attempts to archive one contender's submission tarball before the
    #: failure is classified (a CONTENDER-fault tree is rejected; an INFRA failure
    #: halts finalization rather than advancing an unarchived contender).
    submission_backup_attempts: int = Field(default=2, ge=1)

    # ---- chain writes (anchoring) ----------------------------------------------
    #: Every anchor goes through the injected ChainAdapter (report mode records it;
    #: the real chain submits it) — the SINGLE anchor path. The write is attempted
    #: once; an ambiguous outcome is resolved by independent read-back, never a
    #: blind resubmission.
    # Live Commitments-pallet writes wait for inclusion + finalization; shorter
    # bounds abandon an in-flight worker and leave the outcome ambiguous.
    chain_timeout_seconds: float = Field(default=180.0, gt=0)
    #: Retained as a backwards-compatible config key. Competition commitment
    #: writes are deliberately never retried; only receipt reads are polled.
    chain_retry_attempts: int = Field(default=3, ge=1)
    anchor_receipt_timeout_seconds: float = Field(
        default=DEFAULT_ANCHOR_RECEIPT_TIMEOUT_SECONDS, gt=0
    )
    anchor_receipt_poll_seconds: float = Field(
        default=DEFAULT_ANCHOR_RECEIPT_POLL_SECONDS, gt=0
    )
    #: How long an unresolved anchor CLAIM blocks further anchor attempts.
    #: Within the window a second request is refused outright (409) — that is what
    #: stops two concurrent requests from both reaching the chain. Past it the
    #: claim is treated as a crashed attempt whose outcome is UNKNOWN: only the
    #: IDENTICAL payload may enter READ-ONLY receipt recovery (never another
    #: write), and a DIFFERENT payload is refused until an operator proves that
    #: nothing landed and resolves the claim with release_anchor_claim.
    anchor_claim_stale_seconds: float = Field(default=900.0, gt=0)

    #: Trusted remote scoring worker (spec §05: whoever controls this endpoint
    #: controls the numbers — must be validator-operated).
    scoring_worker_url: str = "http://127.0.0.1:8201"

    #: Working tree: <work_dir>/inputs (sealed input pool, files named by sha256),
    #: <work_dir>/outputs (collected output pool, same naming), <work_dir>/scratch
    #: (per-batch staging, disposable).
    work_dir: Path = Path("./data/orchestrator")

    #: Read-only schema-v14 baseline registry. Earning competition creation
    #: fails closed unless the manifest names this ledger's exact active row and
    #: the track has no unresolved CROWN promotion latch.
    baseline_registry_db_path: Path | None = None

    metrics_port: int = 9104
