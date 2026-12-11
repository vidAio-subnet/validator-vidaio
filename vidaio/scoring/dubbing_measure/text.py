# Copyright 2026 VIDAIO.IO
# SPDX-License-Identifier: Apache-2.0
"""How close what was heard is to what the script says.

Standard library only. Every reading goes through `word_similarity`
(clip.py); the rest of this file is its parts.
"""
import difflib
import re
import unicodedata

# Scripts written without spaces between words (Japanese, Chinese, Thai).
_SPACELESS = ((0x3000, 0x303F), (0x3040, 0x309F), (0x30A0, 0x30FF), (0x3400, 0x4DBF),
              (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF), (0x0E00, 0x0E7F))
_DROP = re.compile(r"[\s、。,．.!?！？・「」()（）\"'%〜ー-]")


def _is_spaceless(ch) -> bool:
    """Whether a character belongs to a script written without spaces."""
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _SPACELESS)


def _spaceless_share(s) -> float:
    """The share of a text's letters and digits that are in such a script, 0 to 1."""
    letters = [c for c in s if c.isalnum()]
    return sum(1 for c in letters if _is_spaceless(c)) / len(letters) if letters else 0.0


def char_similarity(a: str, b: str) -> float:
    """Character by character, without punctuation, spaces or case; 0 to 1."""
    return difflib.SequenceMatcher(None, _DROP.sub("", a).lower(), _DROP.sub("", b).lower()).ratio()


def words(s: str) -> list[str]:
    """The words of a text: lower case, accents folded, punctuation dropped."""
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^\w\s]", " ", s).split()


def word_similarity(a: str, b: str) -> float:
    """Word by word, 0 to 1 (difflib's ratio on the two word lists).

    Whole words, because a mumbled line shares most of its characters with the
    script and few of its words ("a torture army" against "a torturarme" is
    0.88 by characters and 0.4 by words). Accents are folded, so a recogniser's
    missing accent is not held against the voice. A text written without
    spaces is compared by characters instead."""
    if max(_spaceless_share(a), _spaceless_share(b)) >= 0.5:
        return char_similarity(a.replace(" ", ""), b.replace(" ", ""))
    aw, bw = words(a), words(b)
    if not aw or not bw:
        return 0.0
    return difflib.SequenceMatcher(None, aw, bw).ratio()
