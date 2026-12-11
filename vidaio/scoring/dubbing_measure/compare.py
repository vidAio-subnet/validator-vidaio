# Copyright 2026 VIDAIO.IO
# SPDX-License-Identifier: Apache-2.0
"""python -m measure.compare A.json B.json

Says where two runs of the same clip differ: a line read differently, or a
number further apart than rounding explains. Ends with status 1 if they do,
so two machines can be checked against each other in a build.

A reading (`heard`) has to be the same text. A number may differ by its
TOLERANCE, which allows for rounding and for float noise between machines; on
one machine two runs differ by nothing. These tolerances say when two runs
count as the same run. They are not thresholds of the competition.
"""
import argparse
import json
import sys

# How far apart a number may be before it is reported, by the name it has.
TOLERANCE = {"sim": 0.0005, "quality": 0.02, "f0": 1.0, "effort": 0.1, "level": 0.1, "hf": 0.1,
             "copy": 0.005, "start": 0.011, "end": 0.011, "voiced": 0.011, "p": 0.05,
             "lufs": 0.05, "peak_db": 0.05, "speech_seconds": 0.02, "speech_outside_lines": 0.02,
             "overlap_with_original": 0.005, "seconds": 0.001, "seconds_diff": 0.001}
VOICE = 0.005          # a voice likeness, whatever the speaker is called
SKIP = {"speech"}      # a track's list of speech spans: its lines carry the same


def flat(d, at=""):
    """Every value of a nested dictionary as (dotted key, value). Lists are
    left out: the only ones are spans of speech, which the lines carry too."""
    for k, v in d.items():
        here = f"{at}.{k}" if at else str(k)
        if isinstance(v, dict):
            yield from flat(v, here)
        elif not isinstance(v, list):
            yield here, v


def differences(a, b) -> list[str]:
    """One sentence per difference between two outputs: a track or a line in
    one file only, a text read differently, a number further apart than its
    tolerance. It compares the actors' own lines, the original as an entry
    and every entry. The tool block (what ran, and how long) is not compared."""
    out = []

    def actors(run):        # the script's lines as the actors spoke them, in a track's shape
        if "lines" not in run:
            return None
        return {"track": {}, "lines": [{"idx": ln["idx"], **ln.get("actor", {})} for ln in run["lines"]]}

    tracks = [("the actors' lines", actors(a), actors(b)), ("original", a.get("original"), b.get("original"))]
    for name in sorted(set(a.get("entries", {})) | set(b.get("entries", {}))):
        tracks.append((name, a.get("entries", {}).get(name), b.get("entries", {}).get(name)))
    for name, ta, tb in tracks:
        if ta is None and tb is None:
            continue
        if ta is None or tb is None:
            out.append(f"{name}: in one file only")
            continue
        rows = [("track", {k: v for k, v in ta["track"].items() if k not in SKIP},
                 {k: v for k, v in tb["track"].items() if k not in SKIP})]
        if len(ta["lines"]) != len(tb["lines"]):
            out.append(f"{name}: {len(ta['lines'])} lines against {len(tb['lines'])}")
            continue
        rows += [(f"line {ra['idx']}", ra, rb) for ra, rb in zip(ta["lines"], tb["lines"], strict=True)]
        for where, ra, rb in rows:
            fa, fb = dict(flat(ra)), dict(flat(rb))
            for key in sorted(set(fa) | set(fb)):
                va, vb = fa.get(key), fb.get(key)
                if va == vb:
                    continue
                last = key.rsplit(".", 1)[-1]
                number = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (va, vb))
                if number:
                    limit = VOICE if ".voice." in f".{key}" else TOLERANCE.get(last, 0.0)
                    if abs(va - vb) <= limit:
                        continue
                out.append(f"{name}, {where}, {key}: {va!r} against {vb!r}")
    return out


def main():
    """Print the differences; status 1 if there are any, 0 if the runs agree."""
    ap = argparse.ArgumentParser(prog="python -m measure.compare",
                                 description="Where two runs of the same clip differ")
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    with open(args.a, encoding="utf-8") as f:
        a = json.load(f)
    with open(args.b, encoding="utf-8") as f:
        b = json.load(f)
    diff = differences(a, b)
    for line in diff:
        print(line)
    readings = sum(1 for d in diff if d.split(":")[0].endswith(".heard"))
    if diff:
        print(f"{len(diff)} difference{'s' if len(diff) > 1 else ''}; lines read differently: {readings}")
    else:
        print("the two runs agree")
    sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
