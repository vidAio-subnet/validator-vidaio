"""A dubbing packet has no audit tolerance of its own: every value compares exactly unless
the competition's manifest states one (the per-line comparison and the manifest's
tolerances are tested in tests/scoring/test_dubbing_formula.py and
tests/integration/test_dubbing_competition.py)."""

from __future__ import annotations

from vidaio.audit.recompute import DEFAULT_TOLERANCES
from vidaio.scoring.dubbing_formula import LINE_VALUES, TRACK_MEASURES, audit_tolerances


def test_nothing_of_a_dubbing_packet_has_a_default_tolerance():
    # the flat metrics a dubbing packet carries are compared exactly
    assert not [name for name in DEFAULT_TOLERANCES if name.startswith("dub_")]
    # (final_score has the 1e-5 every track's has; a dubbing packet's has to be its own
    # breakdown's final, which follows from values that are compared exactly)
    assert DEFAULT_TOLERANCES["final_score"] == 1e-5
    # and so is every line value and track measure, until a manifest says otherwise
    allowed = audit_tolerances()
    assert set(allowed) == set(LINE_VALUES) | {f"track.{name}" for name in TRACK_MEASURES}
    assert set(allowed.values()) == {0.0}
    assert audit_tolerances({"voice.own": 0.0015})["voice.own"] == 0.0015
