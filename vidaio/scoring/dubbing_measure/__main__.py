# Copyright 2026 VIDAIO.IO
# SPDX-License-Identifier: Apache-2.0
"""python -m measure SCRIPT [--entry NAME=FILE ...] [--out FILE]

Measures the original dialogue and every voice track of a script, prints the
table a person reads first (standard output) and, with --out, writes every
measure as JSON. Progress goes to standard error. It ends with a message and
status 1 when the script cannot be used, a file is missing or a model file is
not the pinned one. The options are described in README.md, "Try it with the
sample".
"""
import argparse
import json
import os
import sys
import time

from . import BadScript, Models, WrongFile, load_script, run
from .models import COMPUTE


def _f(v, spec):
    """A number in the given format, or a dash as wide as the number would be."""
    return format(v, spec) if v is not None else "-".rjust(len(format(0.0, spec)))


def table(out) -> str:
    """The measures a person reads first, one row per line and track."""
    lines = out["lines"]
    c = out["clip"]
    text = [f"{c['id']}: {c['language']}, {c['seconds']:.1f} s, {len(lines)} lines "
            f"({sum(1 for ln in lines if ln['nonverbal'])} without words)"]
    tracks = ([("original (as an entry)", out["original"])] if "original" in out else []) + list(out["entries"].items())
    for name, t in tracks:
        k = t["track"]
        text += ["", f"{name}: {k['lines_with_speech']} of {len(lines)} lines with speech, "
                     f"{k['speech_outside_lines']:.2f} s of speech outside every line, "
                     f"overlap with the original's speech {k['overlap_with_original']:.2f}",
                 "   #  speaker       actor s  words  voice own  other  quality  length x  start    end   copy"]
        for ln, r in zip(lines, t["lines"], strict=True):
            sp, w, v = r["speech"], r.get("words"), r.get("voice") or {}
            rest = [x for s, x in v.items() if s != ln["speaker"]]
            actor = ln["end"] - ln["start"]
            text.append(f"  {r['idx']:>2}  {ln['speaker'][:12]:<12}  {actor:>6.2f}  "
                        f"{_f(w['sim'] if w else None, '5.2f')}  {_f(v.get(ln['speaker']), '9.2f')}  "
                        f"{_f(max(rest) if rest else None, '5.2f')}  {_f(r.get('quality'), '7.2f')}  "
                        f"{_f((sp['end'] - sp['start']) / actor if sp else None, '8.2f')}  "
                        f"{_f(sp['start'] - ln['start'] if sp else None, '+5.2f')}  "
                        f"{_f(sp['end'] - ln['end'] if sp else None, '+5.2f')}  {_f(r.get('copy'), '5.2f')}")
    return "\n".join(text)


def main():
    """The command line: read the script, add the --entry tracks, measure, write, print."""
    ap = argparse.ArgumentParser(
        prog="python -m measure",
        description="Measure voice tracks against a script and the original dialogue, line by line, on the CPU")
    ap.add_argument("script", help="the script file (JSON): language, lines, the original dialogue stem")
    ap.add_argument("--entry", action="append", default=[], metavar="NAME=FILE",
                    help="a voice track to measure; repeat for more (added to the script's own \"entries\")")
    ap.add_argument("--out", help="where to write the measures (JSON); without it only the table is printed")
    ap.add_argument("--compute", choices=COMPUTE, default="int8",
                    help="how Whisper holds its weights (default int8: 4.5 GB of memory at the peak; float32: 8.1 GB)")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads (default 8)")
    ap.add_argument("--models", default=os.environ.get("MEASURE_MODELS"),
                    help="the folder that holds the models (default: the usual caches, or $MEASURE_MODELS)")
    ap.add_argument("--no-original", action="store_true",
                    help="do not measure the original dialogue as an entry")
    args = ap.parse_args()

    def log(s):
        print(s, file=sys.stderr, flush=True)

    try:
        script = load_script(args.script)
    except (BadScript, OSError, json.JSONDecodeError) as e:
        sys.exit(f"The script cannot be used: {e}")
    entries = dict(script["entries"])
    for item in args.entry:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            sys.exit(f"--entry takes NAME=FILE, not {item!r}")
        entries[name] = path
    missing = [p for p in entries.values() if not os.path.isfile(p)]
    if missing:
        sys.exit("No such file: " + ", ".join(missing))

    t = time.monotonic()
    try:
        out = run(script, entries, Models(args.compute, args.threads, args.models, log=log),
                  original=not args.no_original, log=log)
    except WrongFile as e:
        sys.exit(str(e))
    out["tool"]["seconds"]["all"] = round(time.monotonic() - t, 1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
            f.write("\n")
        log(f"wrote {args.out}")
    print(table(out))


if __name__ == "__main__":
    main()
