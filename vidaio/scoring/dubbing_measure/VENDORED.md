# Vendored: per-line measurements of a dub's voice track

This folder is a copy of `measure/` from the dubbing measurement repository of VIDAIO.IO,
taken unchanged.

| | |
|---|---|
| Source | the dubbing measurement repository of VIDAIO.IO, folder `measure/` |
| Commit | `9b3699b` (measure 0.1.0) |
| Licence | Apache-2.0, Copyright 2026 VIDAIO.IO |

**Do not edit these files here.** A change that moves a number is a release of the tool
(its version, its reference output and its documentation move together): make it in the
source repository and copy the new version over. `vendored.json` holds the SHA-256 of every
file and `tests/scoring/test_dubbing_measure_vendored.py` fails when one differs.

The tool measures and decides nothing: no threshold, pass or fail lives in it. The decision
is made in `vidaio/scoring/dubbing_formula.py` from rules anchored in the competition
manifest.

It needs its own pinned packages (`requirements.txt`: other torch and numpy versions than
the scoring worker's `media` extra), so it runs in its own interpreter, as a subprocess of
the scoring worker (`vidaio/scoring_worker/dubbing_backend.py`). Nothing else in `vidaio`
imports its model code.

To update:

```bash
cp <source>/measure/{__init__,__main__,clip,compare,fetch,models,sound,text}.py vidaio/scoring/dubbing_measure/
cp <source>/measure/requirements.txt vidaio/scoring/dubbing_measure/
# then refresh vendored.json (commit, version, hashes) and DUBBING_MEASURE_VERSION in dubbing_backend.py
```
