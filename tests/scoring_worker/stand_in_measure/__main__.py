"""python -m <stand-in> SCRIPT [--entry NAME=FILE ...] --out FILE --compute C --threads N --models DIR

A script file that holds one of the words "ok", "bad", "slow" or "garbage" instead of a
script makes the stand-in answer the way the backend's plumbing tests need. Any other
script is read as the tool's script file and "measured" (see the package docstring).

A voice track can make the stand-in misbehave, as a track might make the tool: its very
first sample is read as a signal (FIRST_SAMPLE below) to end with an error, to never
finish, or to write numbers that are not finite.
"""
import json
import math
import os
import struct
import sys
import time

from . import __version__, helper, models  # relative imports have to work under the bootstrap

FRAME = 0.01      # seconds per frame of the level measure
SPEECH = 0.01     # a frame over this level is "speech"
# The stand-in "hears" a language in the pitch of a tone: the actors of a test item speak
# at SOURCE_HZ, a dub at any other pitch. Words read in the wrong language do not match.
SOURCE_HZ = 330.0
WRONG_LANGUAGE_SIM = 0.25
# what the first sample of a voice track makes the stand-in do
FIRST_SAMPLE = {0.123456: "crash", 0.234567: "hang", 0.345678: "nan"}


def read_wav(path):
    """(mono samples as floats, rate) of a PCM16 or 32-bit float WAV."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        sys.exit(f"No such sound file: {path}")
    pos, fmt = 12, None
    while pos + 8 <= len(data):
        name, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if name == b"fmt ":
            tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            fmt = (tag, channels, rate, bits)
        elif name == b"data":
            tag, channels, rate, bits = fmt
            if tag == 3 and bits == 32:
                flat = struct.unpack(f"<{len(body) // 4}f", body[:len(body) // 4 * 4])
            elif tag == 1 and bits == 16:
                flat = [v / 32768.0 for v in struct.unpack(f"<{len(body) // 2}h", body[:len(body) // 2 * 2])]
            else:
                sys.exit(f"unsupported WAV: {path}")
            frames = len(flat) // channels
            mono = [sum(flat[i * channels:(i + 1) * channels]) / channels for i in range(frames)]
            return mono, rate
        pos += 8 + size + (size & 1)
    sys.exit(f"no samples in {path}")


def levels(x, rate):
    """RMS of every 10 ms frame."""
    n = max(1, int(FRAME * rate))
    return [math.sqrt(sum(v * v for v in x[i:i + n]) / n) for i in range(0, len(x) - n + 1, n)]


def spoken_in_source(x, rate, a, e):
    """Whether the sound in [a, e) is at the actors' pitch (counted by its zero crossings)."""
    lo, hi = int(a * rate), min(len(x), int(e * rate))
    if hi - lo < 2:
        return False
    crossings = sum(1 for i in range(lo + 1, hi) if (x[i - 1] < 0) != (x[i] < 0))
    hz = crossings * rate / (2.0 * (hi - lo))
    return abs(hz - SOURCE_HZ) < 40.0


def r(v, places=3):
    return None if v is None else round(float(v), places)


def measure_line(level, a, e):
    """(speech block or None, mean level of the speech) inside [a, e)."""
    lo, hi = int(round(a / FRAME)), min(len(level), int(round(e / FRAME)))
    active = [i for i in range(lo, hi) if level[i] > SPEECH]
    if not active:
        return None, None
    speech = {"start": r(active[0] * FRAME), "end": r((active[-1] + 1) * FRAME), "voiced": r(len(active) * FRAME)}
    return speech, sum(level[i] for i in active) / len(active)


def actor_block(level, a, e):
    speech, mean = measure_line(level, a, e)
    row = {"seconds": r(e - a), "speech_share": r(speech["voiced"] / (e - a) if speech else 0.0),
           "in_profile": e - a >= 1.0}
    if speech and e - a >= 0.4:
        row.update(f0=120.0, effort=-5.0, level=r(20 * math.log10(mean), 2), hf=-20.0,
                   quality=r(min(5.0, 1.0 + 20 * mean)))
    return row


def track_block(x, rate, script, dialogue, clip_seconds, original=False):
    """One track against the script: a row per line and a block for the track."""
    level = levels(x, rate)
    speakers = sorted({ln["speaker"] for ln in script["lines"]})
    rows, inside = [], set()
    for n, ln in enumerate(script["lines"]):
        a, e = ln["start"], ln["end"]
        inside.update(range(int(round(a / FRAME)), int(round(e / FRAME))))
        speech, mean = measure_line(level, a, e)
        row = {"idx": n, "speech": speech, "words": None}
        text = (ln.get("source") if original else ln.get("text")) or ""
        in_source = spoken_in_source(x, rate, a, e)
        if text.strip() and not ln.get("nonverbal"):
            # the words are read against the source text for the original and against
            # the dub's text for an entry: speech in the other language does not match
            sim = (1.0 if in_source == original else WRONG_LANGUAGE_SIM) if speech else 0.0
            heard = text if speech else ""
            row["words"] = {"slot": {"heard": heard, "sim": sim},
                            "found": {"heard": heard, "sim": sim} if speech else None, "sim": sim}
        if speech:
            length = speech["end"] - speech["start"]
            if length >= 0.4:
                row.update(f0=120.0, effort=-5.0, level=r(20 * math.log10(mean), 2), hf=-20.0,
                           quality=r(min(5.0, 1.0 + 20 * mean)))
            if length >= 1.0:
                spoken = script.get("source_language", "en") if in_source else script["language"]
                row["language"] = {"id": spoken, "p": 0.99}
                row["voice"] = {s: (r(min(1.0, 0.5 + mean)) if s == ln["speaker"] else 0.1) for s in speakers}
            lo, hi = int(a * rate), int(e * rate)
            row["clipped"] = any(abs(v) >= 0.999 for v in x[lo:hi])
        own = dialogue[ln["speaker"]] if isinstance(dialogue, dict) else dialogue
        lo = int(a * own[1])
        same = own[1] == rate and x[int(a * rate):int(a * rate) + 200] == own[0][lo:lo + 200] and any(own[0][lo:lo + 200])
        row["copy"] = 1.0 if same else 0.05
        rows.append(row)
    outside = sum(1 for i, v in enumerate(level) if v > SPEECH and i not in inside)
    seconds = len(x) / rate
    track = {"seconds": r(seconds), "seconds_diff": r(seconds - clip_seconds), "rate": rate, "channels": 1,
             "speech_outside_lines": r(outside * FRAME), "lines_with_speech": sum(1 for row in rows if row["speech"])}
    return {"track": track, "lines": rows}


def main():
    args = sys.argv[1:]
    with open(args[0], encoding="utf-8") as f:
        text = f.read().strip()
    if text == "bad":
        sys.exit("The script cannot be used: no lines")
    if text == "slow":
        time.sleep(60)
    if text == "killed":
        import signal

        os.kill(os.getpid(), signal.SIGKILL)
    out_path = args[args.index("--out") + 1]
    entries = dict(a.split("=", 1) for a in (args[i + 1] for i, x in enumerate(args) if x == "--entry"))
    tool = {"name": "measure", "version": __version__,
            **models.describe(args[args.index("--compute") + 1], int(args[args.index("--threads") + 1]))}
    # what the backend's tests ask about the subprocess itself
    doc = {"tool": tool, "argv": args, "env": dict(os.environ), "cwd": os.getcwd(),
           "path0": sys.path[0] if sys.path else None, "vidaio_imported": "vidaio" in sys.modules,
           "helper": helper.VALUE}
    if text in ("ok", "garbage"):
        doc.update(clip={}, lines=[])
        if "--no-original" not in args:
            doc["original"] = {"track": {}, "lines": []}
        doc["entries"] = {name: {"track": {}, "lines": []} for name in entries}
    else:
        script = json.loads(text)
        base = os.path.dirname(os.path.abspath(args[0]))
        d = script["dialogue"]
        if isinstance(d, dict):
            dialogue = {k: read_wav(os.path.join(base, v)) for k, v in d.items()}
            rate = next(iter(dialogue.values()))[1]
            longest = max(len(x) for x, _ in dialogue.values())
            summed = [sum(x[i] if i < len(x) else 0.0 for x, _ in dialogue.values()) for i in range(longest)]
        else:
            dialogue = read_wav(os.path.join(base, d))
            summed, rate = dialogue
        clip_seconds = len(summed) / rate
        level = levels(summed, rate)
        # as the tool does: the script's own "id" when it has one, else the script
        # file's name without its extension
        clip_id = script["id"] if "id" in script else os.path.splitext(os.path.basename(args[0]))[0]
        doc["clip"] = {"id": clip_id, "language": script["language"],
                       "source_language": script.get("source_language", "en"),
                       "seconds": r(clip_seconds), "rate": rate, "per_speaker_stems": isinstance(d, dict)}
        doc["lines"] = [{"idx": n, "speaker": ln["speaker"], "start": ln["start"], "end": ln["end"],
                         "text": ln.get("text"), "source": ln.get("source"),
                         "nonverbal": bool(ln.get("nonverbal")), "window": [ln["start"], ln["end"]],
                         "actor": actor_block(level, ln["start"], ln["end"])}
                        for n, ln in enumerate(script["lines"])]
        if "--no-original" not in args:
            doc["original"] = track_block(summed, rate, script, dialogue, clip_seconds, original=True)
        doc["entries"] = {}
        for name, path in entries.items():
            x, entry_rate = read_wav(path)
            signal = FIRST_SAMPLE.get(round(x[0], 6)) if x else None
            if signal == "crash":
                sys.exit("the stand-in fell over on this track")
            if signal == "hang":
                time.sleep(60)
            block = track_block(x, entry_rate, script, dialogue, clip_seconds)
            if signal == "nan":
                for row in block["lines"]:
                    if "quality" in row:
                        row["quality"] = float("nan")
            doc["entries"][name] = block
    with open(out_path, "w", encoding="utf-8") as f:
        if text == "garbage":
            f.write("{not json")
        else:
            json.dump(doc, f)


if __name__ == "__main__":
    main()
