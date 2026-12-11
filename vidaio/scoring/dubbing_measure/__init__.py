# Copyright 2026 VIDAIO.IO
# SPDX-License-Identifier: Apache-2.0
"""Per-line measurements of a dub's voice track against its script and the
original dialogue. CPU only. See README.md, "Measuring a voice track".

    from measure import Models, Clip, load_script
    clip = Clip(load_script("sample/tos/script.json"), Models())
    clip.original()                 # the original dialogue, measured as an entry
    clip.file("voice_track.wav")    # one entry

The modules, from the bottom up:

    text.py      how close what was heard is to the script (standard library)
    sound.py     reading files and the measures that need no model (numpy)
    models.py    the pinned models: the only place a model is loaded or called
    clip.py      a script and its dialogue, and voice tracks measured against it
    __main__.py  python -m measure           the command line and its table
    compare.py   python -m measure.compare   where two runs of a clip differ
    fetch.py     python -m measure.fetch     download the models and check them

This package measures and decides nothing: no threshold, pass or fail, or
total belongs in it (AGENTS.md, "Rules of the work"). A change that moves a
number is a new __version__ and a new sample/tos/measures.json.
"""
__version__ = "0.1.0"

from .clip import BadScript, Clip, load_script, run, windows  # noqa: E402
from .models import Models, WrongFile  # noqa: E402
from .text import word_similarity  # noqa: E402

__all__ = ["BadScript", "Clip", "Models", "WrongFile", "load_script", "run", "windows", "word_similarity"]
