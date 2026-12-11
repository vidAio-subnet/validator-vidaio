# Dubbing example contender (CPU only, standard library only). The build has network
# access; the evaluation run has none, so everything the run needs is installed here.
#
# The sandbox builder is not Docker/BuildKit (docs/MINING.md): only plain FROM, COPY,
# RUN, ENV and WORKDIR; no ADD; USER is ignored; an image reference carries a digest OR
# a tag, never both. The image below is pinned by its multi-arch index digest.
#
# python:3.13-slim-bookworm (Python 3.13.15, Debian 12), the base of the VidAIO images.
FROM python@sha256:00faa2debb87529f9f0764e9491d8ba400a3678976616c3bd7cb193745ac20d1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY run.sh dubbing_example.py /app/
RUN chmod 0755 /app/run.sh && chmod 0644 /app/dubbing_example.py

# Fail the build, not the evaluation, when something the run relies on is missing.
RUN command -v timeout >/dev/null && command -v date >/dev/null \
 && python3 -c "import dubbing_example"
