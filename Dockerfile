# syntax=docker/dockerfile:1.7
# VidAIO release image — ONE locked image for every service (they share the codebase;
# docker-compose runs it with a different command per service, so it builds once
# and layer-caches). See the project design record.
#
# What this image must provide, and how it gets it:
#   * ffmpeg + ffprobe WITH libvmaf and the vmaf_v0.6.1 / vmaf_v0.6.1neg models —
#     copied as static binaries from mwader/static-ffmpeg, whose libvmaf is built
#     with the version models COMPILED IN. The scoring code invokes the models by
#     `model=version=vmaf_v0.6.1[neg]` (vidaio/scoring/backends_real.py), i.e. no
#     external model files are needed — verified empirically (a real 2-clip VMAF
#     computes for both models). Debian's own ffmpeg does NOT ship libvmaf, which
#     is why the static build is copied in rather than apt-installed.
#     VERSION MATTERS: pinned to 9.0.x to match the developers' host ffmpeg (9.x).
#     ffmpeg 7.1's `-fps_mode cfr` with no explicit rate defaults the y4m output to
#     25fps, inflating a 20fps source's canonicalized frame count (120 -> 150) past
#     the scoring worker's scratch projection -> every /score 413s
#     `canonicalized_output_too_large`. 9.0 preserves the source rate (measured), so
#     canonicalization matches the projection and rounds actually score.
#   * the `docker` CLI (client only) for the orchestrator's docker-out-of-docker —
#     copied from the official docker:cli image; it talks to the host daemon over
#     the socket the compose file bind-mounts.
#   * the repo installed editable, with the dependency layer separated from the
#     source layer so a code edit rebuilds in seconds (only the tiny editable
#     re-register runs; the heavy dependency wheel layer stays cached).
#   * the dubbing measurement environment under /opt/vidaio/dubbing: a Python 3.12
#     interpreter, the measurement tool's packages installed from their hash lock,
#     and its four models, fetched and checked against their pins while the image
#     is built (the `dubbing-measure` stage below). The scoring worker starts the
#     tool there as a subprocess; nothing of it is in the worker's own environment.

FROM ghcr.io/astral-sh/uv:0.10.2@sha256:94a23af2d50e97b87b522d3cea24aaf8a1faedec1344c952767434f69585cbf9 AS uv-bin

# --- the dubbing measurement environment ---------------------------------------------
# The measurement tool vendored under vidaio/scoring/dubbing_measure pins its packages
# for Python 3.12, and its torch and numpy are other versions than the worker's, so it
# has an interpreter and an environment of its own. Debian 12 has no Python 3.12 and
# this image never lets uv download an interpreter, so the interpreter is the official
# image's, pinned by digest like every other base here. Three things are built, each
# under the path it has in the release image (an environment names its interpreter by
# path, so it is made where it will lie):
#
#   /opt/vidaio/dubbing/python   the interpreter: CPython 3.12.16, its standard library
#   /opt/vidaio/dubbing/venv     the environment, from vidaio/scoring_worker/dubbing_measure.lock
#                                with hashes required (the command in the lock's head)
#   /opt/vidaio/dubbing/models   the model files, fetched by the tool's own fetch.py,
#                                which checks every file against its pin (about 3.3 GB
#                                from Hugging Face and github.com)
#
# The stage reads two things from the build context, the lock and the tool's folder,
# and nothing else: a change anywhere else in the source leaves it, and the 5 GB layer
# the release takes from it, in the build cache. The worker's runtime commitment for
# this track (vidaio/scoring_worker/dubbing_runtime.py) binds the lock's content, the
# tool's files, the model files and the interpreter's version; it does not bind a
# path, so the folders above are a convention of this image and not part of it.
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS dubbing-measure

COPY --from=uv-bin /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1

# The interpreter, taken out of /usr/local (where the release image keeps the worker's
# Python 3.13) into a prefix of its own. It finds its library beside itself
# ($ORIGIN/../lib); the installer the official image ships in site-packages is left
# behind. The check runs it from the new prefix with every module that needs a system
# library.
RUN mkdir -p /opt/vidaio/dubbing/python/bin /opt/vidaio/dubbing/python/lib \
 && cp -a /usr/local/bin/python3.12 /opt/vidaio/dubbing/python/bin/python3.12 \
 && cp -a /usr/local/lib/libpython3.12.so.1.0 /opt/vidaio/dubbing/python/lib/libpython3.12.so.1.0 \
 && cp -a /usr/local/lib/python3.12 /opt/vidaio/dubbing/python/lib/python3.12 \
 && rm -rf /opt/vidaio/dubbing/python/lib/python3.12/site-packages \
 && mkdir /opt/vidaio/dubbing/python/lib/python3.12/site-packages \
 && /opt/vidaio/dubbing/python/bin/python3.12 -I -B -c "import sys; assert sys.prefix == '/opt/vidaio/dubbing/python', sys.prefix; import bz2, ctypes, hashlib, lzma, sqlite3, ssl, uuid, zlib" \
 && uv venv --python /opt/vidaio/dubbing/python/bin/python3.12 /opt/vidaio/dubbing/venv

# The packages: the committed lock, hashes required. PyTorch's index is named again
# because the lock holds no index line; the index strategy is the one the lock was
# made with.
COPY vidaio/scoring_worker/dubbing_measure.lock /opt/vidaio/dubbing/build/dubbing_measure.lock
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/vidaio/dubbing/venv/bin/python --require-hashes \
      --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r /opt/vidaio/dubbing/build/dubbing_measure.lock

# The models: the tool's fetch.py, started the way the scoring worker starts the tool
# (its folder loaded as the package `dubbing_measure` under -I -B). It ends in an error
# unless every file has its pinned hash. What it fetched is made readable for the
# release's unprivileged user (a downloaded weights file is created 0600) and writable
# for nobody.
COPY vidaio/scoring/dubbing_measure /opt/vidaio/dubbing/build/dubbing_measure
RUN /opt/vidaio/dubbing/venv/bin/python -I -B -c "\
import importlib.util, runpy, sys; \
folder = sys.argv[1]; \
spec = importlib.util.spec_from_file_location('dubbing_measure', folder + '/__init__.py', submodule_search_locations=[folder]); \
package = importlib.util.module_from_spec(spec); \
sys.modules['dubbing_measure'] = package; \
spec.loader.exec_module(package); \
sys.argv = ['dubbing_measure.fetch', '--models', sys.argv[2]]; \
runpy.run_module('dubbing_measure.fetch', run_name='__main__', alter_sys=True)" \
      /opt/vidaio/dubbing/build/dubbing_measure /opt/vidaio/dubbing/models \
 && rm -rf /opt/vidaio/dubbing/build \
 && find /opt/vidaio/dubbing/models -name '*.lock' -type f -delete \
 && chmod -R a+rX,go-w /opt/vidaio/dubbing/models

FROM python:3.13-slim-bookworm@sha256:00faa2debb87529f9f0764e9491d8ba400a3678976616c3bd7cb193745ac20d1 AS runtime

# Fixed unprivileged runtime identity. Build/install stages remain root; the final
# release drops permanently to this uid/gid. Production state directories are
# provisioned on the host for 10001:10001 before Compose starts.
RUN groupadd --system --gid 10001 vidaio \
 && useradd --system --uid 10001 --gid 10001 --home-dir /nonexistent \
      --shell /usr/sbin/nologin vidaio

# --- native tools -------------------------------------------------------------------
# HTTPS-only pinned repository checkouts need a real Git client and the system
# trust store. They are installed in both the release and inherited test image.
# The ssh client carries the remote_docker sandbox fallback's forwarded daemon socket.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git openssh-client \
 && rm -rf /var/lib/apt/lists/*

# ffmpeg + ffprobe (static, libvmaf + models built in) and the docker CLI client.
# 9.0.2 build of 2026-11-01 (libvmaf 3.2.1, Alpine 3.24.3 with Brotli 1.2.1): replaces the 2026-08-04 9.0
# build whose bundled Brotli predates the CVE-2026-111497 fix. Scores measured unchanged on the same encodes.
COPY --from=mwader/static-ffmpeg@sha256:041de6c902d5ab44083bdb342253415dec05b9e548847ad79b2085e2c780c455 /ffmpeg /ffprobe /usr/local/bin/
COPY --from=docker:27-cli@sha256:851f91d241214e7c6db86513b270d58776379aacc5eb9c4a87e5b47115e3065c /usr/local/bin/docker /usr/local/bin/docker
COPY --from=uv-bin /uv /uvx /usr/local/bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    OMP_NUM_THREADS=1 \
    OMP_DYNAMIC=FALSE \
    MKL_NUM_THREADS=1 \
    MKL_DYNAMIC=FALSE \
    MKL_CBWR=COMPATIBLE \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    ATEN_CPU_CAPABILITY=default \
    TORCH_HOME=/opt/vidaio/torch

WORKDIR /app

# --- the dubbing measurement environment (built above) -------------------------------
# One layer of about 5 GB, before every layer a change of the worker's own
# dependencies or source rebuilds. It is root's and read-only to the release's user.
COPY --from=dubbing-measure /opt/vidaio/dubbing /opt/vidaio/dubbing
# The interpreter and the environment come from another image than this stage's base:
# every module of the standard library that needs a system library, and every package
# of the environment with native code, has to load here, where they will run.
RUN /opt/vidaio/dubbing/venv/bin/python -I -B -c "import sys; assert sys.base_prefix == '/opt/vidaio/dubbing/python', sys.base_prefix; import bz2, ctypes, hashlib, lzma, sqlite3, ssl, uuid, zlib; import av, ctranslate2, faster_whisper, numpy, onnxruntime, pyloudnorm, soundfile, soxr, torch, torchaudio"

# --- locked production dependency layer ---------------------------------------------
# `uv.lock` is the source of truth.  The release runtime deliberately installs all
# production extras: the default config selects Bittensor + S3, while every scorer
# and auditor must have the CPU media path.  Tests/pytest are excluded from this stage.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev \
      --extra chain --extra storage --extra media --extra modal

# --- source layer (the only layers a code edit invalidates) --------------------------
COPY VERSION ./
COPY vidaio ./vidaio
COPY config ./config
COPY scripts ./scripts
COPY examples ./examples
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev \
      --extra chain --extra storage --extra media --extra modal

ENV PATH="/app/.venv/bin:${PATH}"

# Sanity: the tools the stack cannot run without are actually present in the image.
RUN ffmpeg -hide_banner -filters | grep -qi vmaf \
 && ffprobe -version >/dev/null \
 && docker --version >/dev/null \
 && git --version >/dev/null \
 && ssh -V 2>/dev/null \
 && python scripts/verify_release_dependencies.py --preload-media

# Bind the complete CI/build source identity to the exact Python/config/runtime
# inputs retained by the lean image. The full checkout exists only in this
# throw-away stage; the release receives its deterministic manifest, not tests,
# docs, Git metadata, caches or credentials. Keep these COPY declarations aligned
# with integrity.py's SOURCE_FILES/SOURCE_DIRS. Explicit inputs make it impossible
# for a weakened .dockerignore to copy an operator .env or another undeclared file
# into an image/cache layer before the manifest walk ignores it.
FROM runtime AS runtime-manifest
COPY .dockerignore .env.example .gitignore DEPS.md Dockerfile Makefile README.md STATUS.md VERSION docker-compose.yml pyproject.toml uv.lock /release-source/
COPY vidaio /release-source/vidaio
COPY scripts /release-source/scripts
COPY config /release-source/config
COPY tests /release-source/tests
COPY docs /release-source/docs
COPY deploy /release-source/deploy
COPY examples /release-source/examples
RUN python vidaio/autoupdater/integrity.py /release-source --runtime-root /app \
      --write-runtime-manifest /runtime-release-manifest.json >/dev/null

# Tests live only in the explicit test target.  The default/final `runtime` image
# therefore cannot accidentally ship pytest or the repository's test corpus.
FROM runtime AS test
COPY tests ./tests
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev \
      --extra chain --extra storage --extra media --extra modal --extra dev
RUN python -c "import pytest, pytest_asyncio"

FROM runtime AS release
COPY --from=runtime-manifest /runtime-release-manifest.json /app/runtime-release-manifest.json
# Image-only marker consumed by the payout-runtime identity. A source checkout
# can have the same manifest bytes, but cannot accidentally present itself as the
# canonical scoring/auditing environment. Create it only in the final stage:
# the earlier dependency smoke intentionally runs before a release manifest
# exists and must not claim that it is already a qualified release. Keep these
# bytes aligned with CANONICAL_RUNTIME_MARKER_BYTES in runtime_identity.py.
RUN printf '%s\n' \
      'vidaio-release-runtime/1' \
      'os=linux' \
      'arch=amd64' \
      'aten_cpu_capability=default' \
      'torch_intraop_threads=1' \
      'torch_interop_threads=1' \
      'torch_deterministic_algorithms=error' \
      'torch_mkldnn=disabled' \
      'torch_nnpack=disabled' \
      'mkl_cbwr=COMPATIBLE' \
      > /app/.vidaio-release-runtime \
 && chmod 0444 /app/.vidaio-release-runtime \
 && chmod 0444 /app/runtime-release-manifest.json \
 && python vidaio/autoupdater/integrity.py /app --runtime-root /app \
      --verify-runtime-manifest /app/runtime-release-manifest.json >/dev/null \
 && mkdir -p /opt/vidaio/torch \
 && chown -R 10001:10001 /opt/vidaio/torch

# The scoring worker of this image measures dubbing: its configuration section
# scoring_worker.dubbing names the environment built in the dubbing-measure stage. The
# thread count is part of the runtime commitment a dubbing competition's manifest
# anchors, so it is stated here and not left to a default; the time settings keep the
# defaults of vidaio/scoring_worker/config.py. Only the release sets these: the build's
# dependency smoke and the test image run without them, as a worker that does not score
# dubbing. Whether a dubbing competition may be created at all is another switch
# (competition.dubbing_enabled), which this image leaves off.
ENV VIDAIO__SCORING_WORKER__DUBBING__PYTHON=/opt/vidaio/dubbing/venv/bin/python \
    VIDAIO__SCORING_WORKER__DUBBING__MODELS=/opt/vidaio/dubbing/models \
    VIDAIO__SCORING_WORKER__DUBBING__THREADS=8

# The measurement environment as the release holds it, under exactly those settings:
# the interpreter starts from its own prefix beside the worker's Python 3.13, and the
# worker can state its runtime commitment for the track, which fails unless every model
# file has its pinned hash, every installed package is the lock's and the tool's folder
# holds nothing but the tool. No measurement is run in the build (one run loads 8 GB of
# models). The line it prints is the commitment a manifest has to anchor.
RUN python scripts/verify_release_dependencies.py --dubbing-runtime-only

# Bittensor inspects the process home even for wallet-free reads. Keep the system
# account non-login/nonpersistent, but resolve its runtime home into the fresh,
# hardened /tmp tmpfs required by the production Compose contract. Defining this
# only in the final stage prevents the root build smoke from seeding /tmp with
# root-owned SDK state.
ENV HOME=/tmp
USER 10001:10001

# No default CMD: docker-compose supplies `python scripts/service_entrypoint.py <svc>`.
