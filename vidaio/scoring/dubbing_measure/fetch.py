# Copyright 2026 VIDAIO.IO
# SPDX-License-Identifier: Apache-2.0
"""python -m measure.fetch [--models DIR]

Downloads the models (3.5 GB) and checks each file against its pinned hash,
the speech detector's file inside the faster-whisper package included.
Run it once with the network; after that the measures need none.
"""
import argparse
import os
import sys

from .models import Models


def main():
    """Download every model, check it, and say where each one is."""
    ap = argparse.ArgumentParser(prog="python -m measure.fetch",
                                 description="Download the models and check each file against its pinned hash")
    ap.add_argument("--models", default=os.environ.get("MEASURE_MODELS"),
                    help="the folder to keep them in (default: the usual caches, or $MEASURE_MODELS)")
    args = ap.parse_args()
    m = Models(root=args.models, log=lambda s: print(s, file=sys.stderr, flush=True))
    m.fetch()
    print("Whisper large-v3:", m.whisper_dir())
    print("Silero VAD:", m.vad_file())
    print("CAM++:", m.campplus_file())
    print("UTMOS22:", m.utmos_files()[0])
    print("every file matches its pinned hash")


if __name__ == "__main__":
    main()
