# Dubbing example contender

A minimal, working entry for the dubbing competition track: the input/output contract end
to end and a starting point for your own entry. CPU only, standard library only, and it
says nothing: **it writes silence, so it scores 0 by design.**

| File | Purpose |
| --- | --- |
| `Dockerfile` | digest-pinned Python 3.13 slim; nothing else is installed |
| `run.sh` | the competition entry point: iterates the items, enforces time budgets |
| `dubbing_example.py` | one item: unpack the bundle, read the script, write the voice track |
| `test_local.py` | self-test on a synthetic item, no Docker needed |

## The dubbing track contract

The evaluator runs `/bin/sh /app/run.sh <input_dir> /output` in a sandbox with no
network, a read-only root filesystem (only `/tmp` and the output directory are writable)
and no injected environment variables. Read the input folder from the first argument: on
the live evaluator it is `/evaluation-inputs/clips`, and it holds only the items.

- **Input**: every regular file in the input directory is one item, named by its 64-hex
  sha256 with no extension. It is an uncompressed tar archive (`tar -xf` opens it) with:
  - `script.json`: the target `language`, the `source_language`, and the `lines`: each
    with its `speaker`, its `start` and `end` in seconds from the start of the clip, the
    `text` to say (already fitted to the slot) and the original's words (`source`).
    A line marked `nonverbal` is a wordless sound (a laugh, a scream) and has no text;
  - `mix.wav`: the clip's full sound;
  - `dialogue.wav`, or one `dialogue.<speaker>.wav` per speaker (the script's `dialogue`
    key says which): the original dialogue without music and effects. This is the voice
    to match, line by line;
  - `video.mp4`: the picture, when the item has one.
- **Output**: one file per item in the output directory, under the same name: a
  **voice-only track as long as the clip**. Speech alone: no music, no effects. **WAV at
  48 kHz holding 16-bit or 24-bit PCM or 32-bit float samples, or FLAC at 48 kHz with 16
  or 24 bits; one or two channels.** Nothing else is read: another container, a lossy
  codec, another sample rate or more channels scores the item 0 (`VOICE_TRACK_FORMAT`).
  Plain regular files, mode 0644. This example writes 16-bit PCM WAV at 48 kHz, mono.
- You voice the script. You do not translate or rewrite it: the words are given.
- `run.sh` must exit 0. A non-zero exit, a timeout or an oversized output directory
  zeroes the whole batch; a missing output zeroes only that item.

## How the track you return is read

Before anything is measured the validator turns your file into one canonical track:

- the form is read from the file's own header; a WAV file's samples are taken as stored,
  a FLAC file is decoded losslessly. Nothing is resampled or converted;
- **time is counted in samples**, from the first one on. Write silence where there is
  silence, from the first sample of the clip on;
- samples are clipped to the range -1 to 1 (a float file may hold more; it is measured
  as full scale), and a stereo track is measured as the average of its two channels;
- a sample that is not a finite number (NaN, infinity) fails the item;
- a track longer than the clip plus 30 seconds (or twice the clip, for clips over
  30 seconds) is not measured at all.

## What is measured

Every line of the script is measured on its own, in the window of its time slot, and
held against the **item's own original**: the original actors' recording of the same
line, measured the same way. A line the original could be measured on counts for every
entry; if your track has nothing to measure there (silence, or half a second of speech
where the actor speaks for three), the line fails. **Say every line fully**: under about a
second of found speech the voice and the language cannot be read, and that fails wherever
the actor's own line has a reading. A line whose words are the same in both languages (a
name, "OK") counts for nobody. What is measured, in plain words:

- whether speech is found on the line, and where it starts and ends against the actor's;
- the words: what a speech recogniser reads there, against the script's text, and
  whether it takes the speech for the target language;
- the voice: how much it resembles the line's own original speaker, and how much more
  than the other speakers of the clip;
- the sound: a predicted listening quality, clipping, and how pitch, vocal effort and
  brightness sit against the actor's line;
- your own work: how much of the actor's own recording is in the track. Returning the
  original dialogue, as it is or processed, is not a dub.

The limits on these values are per competition: they are in the manifest's
`dubbing.rules`, public before enrollment. An item's score is built from the share of
lines that pass each group of limits. A group the rules mark as a gate (for example: the
words were said, in the target language) is a condition for the line: a line that fails
it fails every group.

Two things are judged on the whole track: its **length** against the clip's, and
**speech outside every line**. Past the manifest's limits either scores the item 0.

**Wordless lines.** When the manifest's `dubbing.keep_original_nonverbal` is true (the
default), the validator keeps the actor's own sound on those lines in the finished mix:
stay silent there. A sound of your own on a wordless line counts against you where the
rules say so.

## Why an item scores 0

| Reason | What happened |
| --- | --- |
| no output | `run.sh` wrote no file under the item's name |
| `VOICE_TRACK_FORMAT` | the file is not 48 kHz WAV (16-bit or 24-bit PCM, 32-bit float) or 48 kHz FLAC (16 or 24 bits) of one or two channels; the packet says what it is instead |
| `VOICE_TRACK_UNDECODABLE` | a FLAC file the validator's decoder fails on, twice, while it decodes the item's own dialogue |
| `VOICE_TRACK_EMPTY` | it holds no samples |
| `VOICE_TRACK_TOO_LONG` | it runs past the decode limit above |
| `VOICE_TRACK_NOT_FINITE` | it holds a sample that is not a finite number |
| `VOICE_TRACK_UNMEASURABLE` | the measurement fails on this track, twice, on a validator that measures the item's own original without trouble |
| `DUB_LENGTH_MISMATCH` | the track's length differs from the clip's by more than the manifest allows |
| `DUB_SPEECH_OUTSIDE_LINES` | more speech outside the script's lines than the manifest allows |
| nothing passes | the track was measured and no line passes a group of limits (this example: silence) |

## Making it earn

Replace `voice_track(script, folder, frames)` in `dubbing_example.py` with your system:
it gets the script and the folder with the item's files and returns the whole track. Things
that cost entries points:

- **Place every line in its slot.** Start and end where the script says; the actor's
  line in `dialogue*.wav` shows the timing. Leave room between lines.
- **Match the speaker.** One voice per `speaker`, the same throughout the clip.
- **Return speech only.** No music, no effects, no room tone between lines.
- **Mind the length.** One track for the whole clip, as long as the clip.
- **Budget time per batch.** The manifest's `batch_timeout_seconds` bounds one whole
  `run.sh` call (`evaluation_batch_size` items); when the result rules carry a speed
  term, run time counts per second of clip.

## Licences

This example ships its own `LICENSE` (MIT) and `LICENSES.md`, so it is a valid start for
a competition that requires them; `list` shows whether a competition does (see
"Licences" in `docs/MINING.md`). Keep both up to date when you build on it, and pin every
file your Dockerfile downloads by content. `python scripts/competition_precheck.py <repo>
--commit <sha> --commercial` checks the files and flags unpinned downloads.

## Testing locally

```
python3 test_local.py
```

Runs `run.sh` on a synthetic item and checks that one track of the clip's length comes
back. Run from inside the VidAIO repository it builds the item in the exact form the
evaluator mounts and reads the result with the validator's own code.
